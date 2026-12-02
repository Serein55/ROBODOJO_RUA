"""Local persistent JSON RPC shared by the gateway, CLI and agent workspace."""

import json
import socket
import struct
import threading
from uuid import uuid4

MAX_FRAME = 8 * 1024 * 1024


def read_message(stream, first=None):
    first = stream.read(1) if first is None else first
    if not first:
        return None
    header = first + stream.read(3)
    if len(header) != 4:
        raise EOFError("Incomplete RPC header")
    size, = struct.unpack("!I", header)
    if not 0 < size <= MAX_FRAME:
        raise ValueError("Invalid RPC frame size")
    body = stream.read(size)
    if len(body) != size:
        raise EOFError("Incomplete RPC frame")
    return json.loads(body)


def encode(message):
    body = json.dumps(message, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if not 0 < len(body) <= MAX_FRAME:
        raise ValueError("RPC frame too large")
    return struct.pack("!I", len(body)) + body


class RPCError(RuntimeError):
    pass


class ActionUncertain(RPCError):
    def __init__(self, action_id, status):
        self.action_id = action_id
        self.status = status
        super().__init__(f"Action {action_id} has status {status!r}; query action_status before continuing")


class Client:
    def __init__(self, path, timeout=120):
        self.path = str(path)
        self.timeout = timeout
        self._socket = self._stream = None
        self._lock = threading.RLock()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self._lock:
            if self._stream is not None:
                self._stream.close()
                self._stream = None
            if self._socket is not None:
                self._socket.close()
                self._socket = None

    def call(self, operation, **payload):
        wire = encode({**payload, "operation": operation})
        with self._lock:
            try:
                if self._socket is None:
                    self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    self._socket.settimeout(self.timeout)
                    self._socket.connect(self.path)
                    self._stream = self._socket.makefile("rb")
                self._socket.settimeout(self.timeout)
                self._socket.sendall(wire)
                reply = read_message(self._stream)
                if reply is None:
                    raise EOFError("Empty RPC reply")
            except (OSError, EOFError, ValueError):
                self.close()
                raise
            if not reply["ok"]:
                raise RPCError(reply["error"])
            return reply["state"]


class PerceptionClient(Client):
    pass


class RobotClient(Client):
    # A logical client has its own sequence. Separate Python/CLI processes may
    # share an episode without resetting one another's action sequences.
    def __init__(self, path, timeout=120):
        super().__init__(path, timeout)
        self.client_id = uuid4().hex
        self._sequence = 0
        self.observation_id = None
        self._pending = None

    def observe(self):
        with self._lock:
            result = self.call("observe")
            self.observation_id = result["observation_id"]
            return result

    def preview(self, plan, *, guards=None):
        with self._lock:
            if self.observation_id is None:
                self.observe()
            return self.call("preview", steps=plan, guards=guards or {}, observation_id=self.observation_id)

    def action_status(self, action_id):
        return self.call("action_status", client_id=self.client_id, action_id=action_id)

    def _motion(self, operation, *, observation_id=None, **payload):
        with self._lock:
            if self._pending is not None:
                previous = self.action_status(self._pending)
                if previous["status"] not in ("done", "rejected"):
                    raise ActionUncertain(self._pending, previous["status"])
                self.observation_id = previous.get("result", {}).get("observation_id")
                self._pending = None
            if observation_id is None:
                if self.observation_id is None:
                    self.observe()
                observation_id = self.observation_id
            self._sequence += 1
            action_id = self._sequence
            try:
                result = self.call(operation, client_id=self.client_id, action_id=action_id,
                                   observation_id=observation_id, **payload)
            except RPCError as exc:
                try:
                    status = self.action_status(action_id)
                except (OSError, EOFError, ValueError, RPCError):
                    self._pending = action_id
                    raise ActionUncertain(action_id, "unavailable") from exc
                if status["status"] not in ("done", "rejected"):
                    self._pending = action_id
                    raise ActionUncertain(action_id, status["status"]) from exc
                raise
            except (OSError, EOFError, ValueError):
                self._pending = action_id
                try:
                    status = self.action_status(action_id)
                except (OSError, EOFError, ValueError, RPCError):
                    raise ActionUncertain(action_id, "unavailable") from None
                if status["status"] not in ("done", "rejected"):
                    raise ActionUncertain(action_id, status["status"]) from None
                self._pending = None
                result = status.get("result")
                if result is None:
                    raise RPCError(status["error"]) from None
            self.observation_id = result.get("observation_id", result.get("step"))
            return result

    def run(self, steps, *, guards=None, show="", show_on_stop="top active_wrist",
            plan_digest=None, observation_id=None, stop_after=None):
        controls = {} if stop_after is None else {"stop_after": stop_after}
        return self._motion("run", observation_id=observation_id, steps=steps, guards=guards or {},
                            show=show, show_on_stop=show_on_stop, plan_digest=plan_digest, **controls)

    def execute_trajectory(self, spec, *, guards=None, show="", show_on_stop="top active_wrist",
                           plan_digest=None, observation_id=None):
        return self.run([{**spec, "kind": "trajectory"}], guards=guards, show=show,
                        show_on_stop=show_on_stop, plan_digest=plan_digest,
                        observation_id=observation_id)

    def act(self, action, *, guards=None):
        return self._motion("act", action=action, guards=guards or {})
