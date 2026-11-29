"""Single-request JSON protocol between the agent/ROS 2 and Isaac Sim processes."""

import json
import socket


MAX_MESSAGE = 65536
MAX_TRUTH_REPLY = 131072


def request(path, operation, payload=None, *, timeout=60):
    message = {"operation": operation}
    if payload is not None:
        message.update(payload)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(str(path))
        conn.sendall(json.dumps(message).encode() + b"\n")
        with conn.makefile("rb") as stream:
            limit = MAX_TRUTH_REPLY if operation == "placement_truth" else MAX_MESSAGE
            raw = stream.readline(limit)
            if not raw:
                raise RuntimeError(f"Empty reply from simulator socket for {operation!r}")
            reply = json.loads(raw)
    if not reply["ok"]:
        raise RuntimeError(reply["error"])
    return reply["state"]
