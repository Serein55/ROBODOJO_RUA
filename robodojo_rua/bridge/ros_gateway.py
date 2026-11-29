"""Give the Codex shell sandbox a bounded Unix socket to host ROS 2 services."""

import argparse
import json
import os
from pathlib import Path
import socketserver
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robodojo_rua.bridge.ipc import MAX_MESSAGE, request
from robodojo_rua.bridge.ros_bridge import OPERATIONS
from robodojo_rua.bridge.ros_call import call


def public_observation(snapshot, frames):
    fields = ("task", "instruction", "detailed_instruction", "camera", "robot", "initial_robot",
              "grip_commands", "home_reserve_steps", "step", "max_actions", "episode_end")
    state = {key: snapshot[key] for key in fields if key in snapshot}

    def export(name):
        # Only simulator-produced camera images are mounted inside the coding workspace.
        if Path(name).name != name or not name.endswith((".jpg", ".png")):
            raise ValueError("Invalid camera frame")
        try:
            os.link(frames.parent / name, frames / name)
        except FileExistsError:
            pass
        return "/frames/" + name

    state["frame"] = export(snapshot["frame"])
    state["wrist_frames"] = {arm: export(name) for arm, name in snapshot.get("wrist_frames", {}).items()}
    return state


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(60)
        try:
            message = json.loads(self.rfile.readline(MAX_MESSAGE))
            operation = message["operation"]
            if operation == "act":
                action = message.get("action")
                if not isinstance(action, dict):
                    raise ValueError("Action must be a JSON object")
                reply = {"ok": True, "state": request(self.server.sim_socket, operation, {"action": action})}
            elif operation == "placement_truth" and self.server.public_frames is None:
                reply = {"ok": True, "state": request(self.server.sim_socket, operation)}
            elif operation in OPERATIONS:
                reply = {"ok": True, "state": call(operation)}
            else:
                raise ValueError("Unknown RoboDojo ROS operation")
            if self.server.public_frames is not None:
                reply["state"] = public_observation(reply["state"], self.server.public_frames)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            reply = {"ok": False, "error": str(exc)}
        self.wfile.write(json.dumps(reply, allow_nan=False).encode() + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("--public-frames", type=Path)
    args = parser.parse_args()
    if args.public_frames:
        args.public_frames.mkdir(exist_ok=True)
    with socketserver.UnixStreamServer(str(args.socket), Handler) as server:
        server.public_frames = args.public_frames
        server.sim_socket = args.socket.with_name("sim.sock")
        args.socket.chmod(0o600)
        try:
            server.serve_forever()
        finally:
            args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
