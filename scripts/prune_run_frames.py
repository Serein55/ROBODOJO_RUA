"""Prune redundant intermediate camera frames from a RoboDojo-OpenRUA run directory.

Keeps:
- Encoded 3-view MP4 video (*_continuous_3view.mp4) and video-metadata.json
- Initial and final head frames (cam_head_0000.png + final_frame from state/result JSON)
- All JSON results, logs, bridge traces, eval_result/, and workspace/

Removes (only after MP4 exists for video frames, so interrupted runs stay recoverable):
- observations/ (hardlink mirror mounted into the sandbox during the run)
- Intermediate cam_head_*.png frames
- video_frames/, video_output_frames/, and video_cam_*.jpg once *_continuous_3view.mp4 is non-empty
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil


def _keep_head_frames(run_dir: Path) -> set[str]:
    keep = {"cam_head_0000.png"}
    for name in ("initial-state.json", "final-state.json", "task-result.json", "policy-result.json"):
        path = run_dir / name
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        for key in ("frame", "final_frame"):
            val = data.get(key)
            if isinstance(val, str) and val:
                keep.add(Path(val).name)
    return keep


def _has_valid_video(run_dir: Path) -> bool:
    for mp4 in run_dir.glob("*_continuous_3view.mp4"):
        try:
            if mp4.is_file() and mp4.stat().st_size > 1024:
                return True
        except OSError:
            pass
    return False


def _dir_stats(path: Path) -> tuple[int, int]:
    files = 0
    seen_inodes: set[tuple[int, int]] = set()
    total_bytes = 0
    for root, _, names in os.walk(path):
        for name in names:
            p = Path(root) / name
            try:
                st = p.lstat()
            except OSError:
                continue
            files += 1
            ino = (st.st_dev, st.st_ino)
            if ino not in seen_inodes:
                seen_inodes.add(ino)
                total_bytes += st.st_size
    return files, total_bytes


def prune_run(run_dir: Path, *, dry_run: bool = False) -> dict:
    run_dir = run_dir.resolve()
    if not run_dir.is_dir():
        return {"run_dir": str(run_dir), "skipped": True, "reason": "not a directory"}

    _, before_bytes = _dir_stats(run_dir)
    keep_head = _keep_head_frames(run_dir)
    has_video = _has_valid_video(run_dir)

    removed_files = 0
    removed_dirs = 0

    # 1. Remove sandbox hardlink mirror observations/
    obs_dir = run_dir / "observations"
    if obs_dir.is_dir():
        cnt, _ = _dir_stats(obs_dir)
        removed_files += cnt
        removed_dirs += 1
        if not dry_run:
            shutil.rmtree(obs_dir, ignore_errors=True)

    # 2. Remove intermediate cam_head_*.png (keep initial & final)
    for png in run_dir.glob("cam_head_*.png"):
        if png.name in keep_head:
            continue
        removed_files += 1
        if not dry_run:
            png.unlink(missing_ok=True)

    # 3. Remove raw video frames only when encoded MP4 is present and valid
    if has_video:
        for dname in ("video_frames", "video_output_frames"):
            dpath = run_dir / dname
            if dpath.is_dir():
                cnt, _ = _dir_stats(dpath)
                removed_files += cnt
                removed_dirs += 1
                if not dry_run:
                    shutil.rmtree(dpath, ignore_errors=True)
        for jpg in run_dir.glob("video_cam_*.jpg"):
            removed_files += 1
            if not dry_run:
                jpg.unlink(missing_ok=True)

    if dry_run:
        # Estimate freed bytes by counting unique inodes that will have no remaining links
        # (cam_head_*.png not kept + video_cam_*.jpg if has_video).
        est_freed = 0
        for png in run_dir.glob("cam_head_*.png"):
            if png.name not in keep_head:
                try:
                    est_freed += png.stat().st_size
                except OSError:
                    pass
        if has_video:
            for jpg in run_dir.glob("video_cam_*.jpg"):
                try:
                    est_freed += jpg.stat().st_size
                except OSError:
                    pass
        after_bytes = max(0, before_bytes - est_freed)
    else:
        _, after_bytes = _dir_stats(run_dir)

    return {
        "run_dir": run_dir.name,
        "has_video": has_video,
        "kept_head_frames": sorted(keep_head),
        "removed_files": removed_files,
        "removed_dirs": removed_dirs,
        "before_mb": round(before_bytes / 1e6, 1),
        "after_mb": round(after_bytes / 1e6, 1),
        "freed_mb": round(max(0, before_bytes - after_bytes) / 1e6, 1),
        "dry_run": dry_run,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="*", type=Path, help="Run directories to prune")
    parser.add_argument("--dry-run", action="store_true", help="Report estimated savings without deleting")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-run JSON output")
    args = parser.parse_args()

    total_freed = 0.0
    for rd in args.run_dirs:
        res = prune_run(rd, dry_run=args.dry_run)
        total_freed += float(res.get("freed_mb", 0.0))
        if not args.quiet:
            print(json.dumps(res, ensure_ascii=False))
    if len(args.run_dirs) > 1 and not args.quiet:
        print(f"Total freed: {total_freed:.1f} MB ({'dry-run' if args.dry_run else 'done'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
