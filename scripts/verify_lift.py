"""Check sustained simulated object elevation after a RoboDojo pickup."""

import argparse
import json
from pathlib import Path


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify(run, minimum_lift_cm, minimum_steps):
    audit = read_rows(run / "lift-audit.jsonl")
    states = read_rows(run / "bridge.jsonl")
    if not audit or not states or audit[0]["step"] != 0 or not audit[0]["objects"]:
        raise ValueError("Missing initial or final pickup measurements")

    final = audit[-1]
    state = states[-1]
    if (final["step"], final["frame"]) != (state["step"], state["frame"]):
        raise ValueError("Final object measurement and robot state refer to different frames")

    initial = audit[0]["objects"]
    object_lifts = {
        name: (position[2] - initial[name][2]) * 100
        for name, position in final["objects"].items()
        if name in initial
    }
    if not object_lifts:
        raise ValueError("No object appears in both the initial and final measurements")
    target = max(object_lifts, key=object_lifts.get)
    baseline = initial[target][2]
    sustained_steps = 0
    for sample in reversed(audit):
        position = sample["objects"].get(target)
        if sample["step"] != final["step"] - sustained_steps or position is None:
            break
        if (position[2] - baseline) * 100 < minimum_lift_cm:
            break
        sustained_steps += 1

    return {
        "object": target,
        "lift_cm": round(object_lifts[target], 3),
        "consecutive_final_steps": sustained_steps,
        "height_check_passed": sustained_steps >= minimum_steps,
        "final_head_frame": final["frame"],
        "final_wrist_frames": state.get("wrist_frames", {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--min-lift-cm", type=float, default=10)
    parser.add_argument("--min-steps", type=int, default=3)
    args = parser.parse_args()
    if args.min_steps < 1 or not 0 < args.min_lift_cm < float("inf"):
        parser.error("minimum lift and step count must be positive and finite")
    try:
        report = verify(args.run, args.min_lift_cm, args.min_steps)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["height_check_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
