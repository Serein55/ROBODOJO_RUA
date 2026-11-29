"""Read a RoboDojo ROS 2 service or simulator action through the host gateway."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robodojo_rua.bridge.ipc import request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--action")
    args = parser.parse_args()
    try:
        payload = {"action": json.loads(args.action)} if args.action is not None else None
        if payload is not None and not isinstance(payload["action"], dict):
            raise ValueError("Action must be a JSON object")
        state = request(args.socket, args.operation, payload)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(str(exc)) from None

    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
