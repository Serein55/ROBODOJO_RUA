"""Read a RoboDojo ROS 2 service or simulator action through the host gateway."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robodojo_rua.bridge.ipc import request
from robodojo_rua.bridge.rpc import RobotClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--action")
    parser.add_argument("--payload", help="JSON object for preview, run or action_status")
    args = parser.parse_args()
    try:
        payload = json.loads(args.payload) if args.payload is not None else {}
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a JSON object")
        if args.action is not None:
            payload["action"] = json.loads(args.action)
        methods = {"observe", "act", "preview", "run", "execute_trajectory"}
        gateway = Path(args.socket).name != "sim.sock"
        if gateway and (args.operation in methods or args.operation == "action_status"):
            with RobotClient(args.socket) as client:
                if args.operation == "preview":
                    state = client.preview(payload["steps"], guards=payload.get("guards"))
                elif args.operation == "action_status":
                    state = client.call("action_status", **payload)
                else:
                    state = getattr(client, args.operation)(**payload)
        else:
            state = request(args.socket, args.operation, payload)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, EOFError) as exc:
        raise SystemExit(str(exc)) from None

    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
