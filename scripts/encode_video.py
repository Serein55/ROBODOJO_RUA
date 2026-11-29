"""Encode a 3-view MP4 from saved video_frames/ when a run was interrupted before finish_recording()."""

import argparse
import json
from pathlib import Path
import subprocess


CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def encode(run_dir: Path, fps: int = 1, output_name: str | None = None) -> Path:
    run_dir = run_dir.resolve(strict=True)
    frame_dir = run_dir / "video_frames"
    counts = []
    for cam in CAMERAS:
        cam_dir = frame_dir / cam
        if not cam_dir.is_dir():
            raise FileNotFoundError(f"Missing camera frame directory: {cam_dir}")
        counts.append(len(list(cam_dir.glob("*.jpg"))))
    frame_count = min(counts)
    if frame_count <= 0:
        raise RuntimeError(f"No JPEG frames found in {frame_dir}")

    task = run_dir.name.split(".")[0]
    initial = run_dir / "initial-state.json"
    if initial.is_file():
        task = json.loads(initial.read_text()).get("task", task)
    output = run_dir / (output_name or f"{task}_continuous_3view.mp4")

    command = ["ffmpeg", "-y", "-loglevel", "warning"]
    for cam in CAMERAS:
        command += ["-framerate", str(fps), "-i", str(frame_dir / cam / "%04d.jpg")]
    command += [
        "-filter_complex", "[0:v][1:v][2:v]hstack=inputs=3:shortest=1[v]",
        "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-r", str(fps), "-frames:v", str(frame_count),
        "-movflags", "+faststart", str(output),
    ]
    with (run_dir / "video-encode.log").open("w") as log:
        subprocess.run(command, check=True, timeout=300, stdout=log, stderr=subprocess.STDOUT)
    metadata = {
        "file": output.name,
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": round(frame_count / fps, 3),
        "recovered_from_video_frames": True,
        "cameras": list(CAMERAS),
        "layout": "horizontal head, left wrist, right wrist",
    }
    (run_dir / "video-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--fps", type=int, default=1)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    encode(args.run_dir, fps=args.fps, output_name=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
