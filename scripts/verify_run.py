"""Confirm a real motion changed joint state and the main-camera image."""

import json
import math
from pathlib import Path
import sys

from PIL import Image, ImageChops


def verify(directory):
    with (directory / "bridge.jsonl").open() as stream:
        states = [json.loads(line) for line in stream]
    before, after = states
    side, command = after["operation"].split("_")
    if before["step"] != 0 or after["step"] != 1 or command not in ("j1p", "j1m"):
        raise RuntimeError("Expected an initial frame and one shoulder jog")
    name = f"{side}_arm_joint_state"
    delta = math.degrees(after["robot"][name][0] - before["robot"][name][0])
    signed_delta = delta if command.endswith("p") else -delta
    if not 0.5 < signed_delta < 9:
        raise RuntimeError(f"Measured joint change has the wrong magnitude or sign: {delta:.3f}°")
    with (directory / "codex.events.jsonl").open() as stream:
        records = (json.loads(line) for line in stream)
        events = [record["data"] for record in records if record["kind"] == "agent_event"]
    completed = [
        event["data"] for event in events
        if event["kind"] == "item" and event["data"]["phase"] == "completed"
    ]
    views = {}
    for position, item in enumerate(completed):
        if item["text"] == "imageView":
            frame = Path(item["details"]["path"]).name
            views.setdefault(frame, []).append(position)
    moves = [
        position for position, item in enumerate(completed)
        if item["kind"] == "command" and f"robotctl {after['operation']}" in item["text"]
        and item["details"].get("exitCode") == 0
    ]
    if before["frame"] not in views or after["frame"] not in views:
        raise RuntimeError("Codex did not open both camera frames")
    if len(moves) != 1 or not min(views[before["frame"]]) < moves[0] < max(views[after["frame"]]):
        raise RuntimeError("Expected Codex to view the initial frame, jog the arm and view the next frame")
    with Image.open(directory / before["frame"]) as a, Image.open(directory / after["frame"]) as b:
        difference = ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox()
    if difference is None:
        raise RuntimeError("Main-camera image did not change after the motion")
    report = {
        "task": before["task"],
        "seed": before["seed"],
        "layout": before["layout"],
        "renderer": after["renderer"],
        "motion": after["operation"],
        "joint_1_delta_deg": round(delta, 3),
        "before": before["frame"],
        "after": after["frame"],
        "codex_opened_frames": sorted(views),
        "episode_success": after["episode_success"],
        "smoke_test_passed": True,
    }
    (directory / "smoke-result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
