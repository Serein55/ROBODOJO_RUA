"""CPU authority for the episode's robot motion and public observations."""

import argparse
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import socketserver
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robodojo_rua.bridge.ipc import MAX_MESSAGE, request
from robodojo_rua.bridge.motion import ARMS, MotionExecutor, PlanError
from robodojo_rua.bridge.rpc import encode, read_message

JOGS = {f"{arm}_{command}" for arm in ARMS for command in ("j1p", "j1m", "j2p", "j2m", "open", "close")}


def public_observation(snapshot, frames):
    fields = ("task", "instruction", "detailed_instruction", "camera", "robot", "initial_robot",
              "grip_commands", "gripper_readings", "home_reserve_steps", "step", "max_actions", "episode_end")
    state = {key: snapshot[key] for key in fields if key in snapshot}
    camera = snapshot.get("camera", {})
    calibration = ("intrinsic_matrix", "extrinsic_matrix", "extrinsic_convention", "shape")
    state["camera"] = {k: camera[k] for k in (*calibration, "table_surface_z", "table_plane_source",
                         "table_plane_support", "table_plane_mad_mm") if k in camera}
    if "wrist_cameras" in camera:
        state["camera"]["wrist_cameras"] = {
            arm: {k: cam[k] for k in calibration if k in cam}
            for arm, cam in camera["wrist_cameras"].items() if arm in ARMS}
    joints = {f"{arm}_{key}" for arm in ARMS for key in ("ee_pose", "arm_joint_state", "ee_joint_state")}
    for key in ("robot", "initial_robot"):
        state[key] = {k: v for k, v in snapshot.get(key, {}).items() if k in joints}
    state["grip_commands"] = {k: v for k, v in snapshot.get("grip_commands", {}).items() if k in ARMS}
    state["gripper_readings"] = {a: {k: r[k] for k in ("gap_mm", "joint_positions_m") if k in r}
                                 for a, r in snapshot.get("gripper_readings", {}).items() if a in ARMS}
    state["observation_id"] = snapshot["step"]

    def export(name):
        if Path(name).name != name or not name.endswith((".jpg", ".png")):
            raise ValueError("Invalid camera frame")
        if frames is None:
            return name
        try:
            os.link(frames.parent / name, frames / name)
        except FileExistsError:
            pass
        return "/frames/" + name

    state["frame"] = export(snapshot["frame"])
    state["wrist_frames"] = {arm: export(name) for arm, name in snapshot.get("wrist_frames", {}).items() if arm in ARMS}
    return state


class Gateway:
    def __init__(self, sim_socket, frames):
        self.sim_socket = sim_socket
        self.frames = frames
        self.lock = threading.Lock()
        self.ledger_lock = threading.Lock()
        self.ledger = OrderedDict()
        self.sequences = {}
        self._published = None
        self._sim_uncertain = False
        self.motion = MotionExecutor(lambda: request(sim_socket, "observe"), self._act, self.publish)

    def _act(self, action):
        # If this private request is interrupted there is no sim action receipt
        # to recover. Freeze the episode's motion instead of guessing.
        self._sim_uncertain = True
        state = request(self.sim_socket, "act", {"action": action})
        self._sim_uncertain = False
        return state

    def publish(self, snapshot):
        versions = {"attachment_version": self.motion.attachment_version, "scene_version": self.motion.scene_version,
                    "held_capsules": dict(self.motion.attachments)}
        if self.frames is None:
            return {**public_observation(snapshot, None), **versions}
        if (self._published is not None and self._published["observation_id"] == snapshot["step"]
                and self._published["attachment_version"] == versions["attachment_version"]
                and self._published["scene_version"] == versions["scene_version"]):
            return self._published
        state = {**public_observation(snapshot, self.frames), **versions}
        path = self.frames / f"snapshot_{state['step']:05d}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, separators=(",", ":"), allow_nan=False))
        temp.replace(path)
        latest = self.frames / "latest.json"
        temp = latest.with_suffix(".tmp")
        temp.unlink(missing_ok=True)
        os.link(path, temp)
        temp.replace(latest)
        self._published = state
        return state

    @staticmethod
    def _identity(message):
        client = message.get("client_id")
        action = message.get("action_id")
        if not isinstance(client, str) or not 1 <= len(client) <= 80 or type(action) is not int or action <= 0:
            raise ValueError("Motion requires client_id and positive integer action_id")
        return client, action

    def _status(self, message):
        key = self._identity(message)
        with self.ledger_lock:
            entry = self.ledger.get(key)
            if entry:
                return {field: entry[field] for field in ("status", "result", "error") if field in entry}
            return {"status": "expired" if key[1] <= self.sequences.get(key[0], 0) else "unknown"}

    def _execute(self, message, framed):
        if not framed:
            raise ValueError("Motion requires the persistent RobotClient protocol")
        key = self._identity(message)
        fingerprint = hashlib.sha256(json.dumps(message, sort_keys=True, allow_nan=False).encode()).digest()
        with self.ledger_lock:
            prev = self.ledger.get(key)
            if prev is not None:
                if prev["fingerprint"] != fingerprint:
                    raise ValueError("action_id has already been used with a different request")
                if "result" in prev:
                    return prev["result"]
                raise ValueError(prev.get("error", "Action in progress; query action_status"))
            if key[1] <= self.sequences.get(key[0], 0):
                raise ValueError("action_id is older than this client's last action")
            self.sequences[key[0]] = key[1]
            entry = self.ledger[key] = {"status": "running", "fingerprint": fingerprint}
        try:
            with self.lock:
                obs = self.motion.observe()
                if self._sim_uncertain:
                    raise RuntimeError("The simulator's previous action is unresolved; motion is stopped")
                operation = message["operation"]
                if type(message.get("observation_id")) is not int or message["observation_id"] != obs["step"]:
                    if operation == "act":
                        raise PlanError("stale_observation", observation_id=obs["step"])
                    result = self.motion.reply(obs, 0, stopped={"reason": "stale_observation", "observation_id": obs["step"]})
                    with self.ledger_lock:
                        entry.update(status="done", result=result)
                        self._trim_ledger()
                    return result
                if operation == "act":
                    if obs.get("episode_end") or self.motion._remaining(obs) == 0:
                        raise PlanError("episode_end")
                    result = self.motion.legacy(obs, message["action"], message.get("guards", {}), preserve_debug=self.frames is None)
                else:
                    show, stop_show = message.get("show", ""), message.get("show_on_stop", "top active_wrist")
                    for value in (show, stop_show):
                        if not isinstance(value, str) and not (isinstance(value, list) and all(isinstance(x, str) for x in value)):
                            raise ValueError("show must be a string or list of camera names")
                    guards = message.get("guards", {})
                    steps = message["steps"] if operation == "run" else [{**message["spec"], "kind": "trajectory"}]
                    active = tuple(arm for arm in ARMS if any(isinstance(s, dict) and (
                        arm in s or any(isinstance(f, dict) and arm in f for f in s.get("frames", []))
                    ) for s in steps)) if isinstance(steps, list) else ()
                    if isinstance(steps, list) and any(isinstance(step, dict) and step.get("kind") == "home" and
                                                       not set(ARMS).intersection(step) for step in steps):
                        active = ARMS
                    digest = message.get("plan_digest")
                    stop_after = message.get("stop_after")
                    if stop_after is not None and (operation != "run" or not digest or type(stop_after) is not int
                                                   or not isinstance(steps, list) or not 1 <= stop_after <= len(steps)):
                        raise ValueError("stop_after needs a preview digest and a valid number of steps")
                    try:
                        compiled = self.motion.compile(obs, steps, guards, digest)
                    except PlanError as exc:
                        result = self.motion.reply(obs, 0, show=stop_show, arms=active, stopped=exc.stop)
                    else:
                        result = self.motion.run(obs, compiled, show, stop_show, stop_after=stop_after)
        except (OSError, EOFError, KeyError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
            with self.ledger_lock:
                entry.update(status="uncertain" if self._sim_uncertain else "rejected", error=str(exc))
                self._trim_ledger()
            raise
        with self.ledger_lock:
            entry.update(status="done", result=result)
            self._trim_ledger()
        return result

    def _trim_ledger(self):
        if len(self.ledger) > 256:
            for key in list(self.ledger):
                if self.ledger[key]["status"] != "running":
                    del self.ledger[key]
                    if len(self.ledger) <= 256:
                        break

    def dispatch(self, message, *, framed=True, private=False):
        operation = message["operation"]
        if private:
            if operation != "sync_scene":
                raise ValueError("Only scene synchronization is accepted on this socket")
            with self.lock:
                before = self.motion.scene_version
                result = self.motion.sync_scene(message["version"], message["obstacles"])
                if self._published is not None and self.motion.scene_version != before:
                    self.publish(self.motion.observe())
                return result
        if operation == "action_status":
            return self._status(message)
        if operation in ("act", "run", "execute_trajectory") and (framed or self.frames is not None):
            return self._execute(message, framed)
        with self.lock:
            if operation == "observe":
                return self.publish(self.motion.observe())
            if operation == "set_attachment":
                obs = self.motion.observe()
                arm = message["arm"]
                caps = self.motion._parse_held_capsules({arm: message["capsules"]}).get(arm, [])
                if (message.get("observation_id") != obs["step"] or
                    (message.get("attachment_version") != self.motion.attachment_version and self.motion.attachments.get(arm, []) != caps)):
                    raise ValueError("Stale attachment state; observe again")
                self.motion.set_attachment(arm, caps)
                return self.publish(obs)
            if operation == "preview":
                obs = self.motion.observe()
                self.publish(obs)
                if message.get("observation_id") != obs["step"]:
                    raise PlanError("stale_observation", observation_id=obs["step"])
                try:
                    plan = self.motion.compile(obs, message["steps"], message.get("guards", {}))
                except PlanError as exc:
                    spare = self.motion._remaining(obs) - (self.motion._return_estimate(self.motion._kinematics(obs), obs,
                            self.motion._positions(obs)) if obs.get("home_reserve_steps") else 0)
                    return {"ok": False, "motion_ok": False, "physical_state": "unknown", "next_allowed": "replan",
                            "spare_steps": spare,
                            "remaining_after_home": spare, "stopped": exc.stop, "observation_id": obs["step"],
                            "scene_version": self.motion.scene_version, "step_cost": 0}
                costs = [len(s.frames) for s in plan.segments]
                spare = self.motion._remaining(obs) - sum(costs) - plan.segments[-1].reserve
                return {"ok": True, "motion_ok": True, "physical_state": "unknown", "next_allowed": "execute_preview",
                        "spare_steps": spare, "remaining_after_home": spare, "segment_costs": costs, "observation_id": plan.observation_id, "obs_id": plan.observation_id,
                        "scene_version": plan.scene_version, "plan_digest": plan.digest,
                        "waypoints_3d": plan.paths, "step_cost": 0,
                        "est_step_cost": sum(costs),
                        "est_return_steps": plan.segments[-1].reserve,
                        "target_poses": [s.goal for s in plan.segments]}
            if self.frames is None and operation == "act":
                return self.publish(request(self.sim_socket, operation, {"action": message["action"]}))
            if operation in JOGS:
                if self._sim_uncertain:
                    raise RuntimeError("The simulator's previous action is unresolved; motion is stopped")
                snapshot = self.motion.observe()
                if snapshot.get("episode_end") or self.motion._remaining(snapshot) == 0:
                    raise PlanError("episode_end")
                self.motion.check_jog(snapshot, operation)
                self._sim_uncertain = True
                state = request(self.sim_socket, operation)
                self._sim_uncertain = False
                self.motion.reconcile_open(state)
                return self.publish(state)
        raise ValueError(f"Unknown robot operation: {operation!r}")


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(300)
        while True:
            framed = True
            try:
                first = self.rfile.read(1)
                if not first:
                    return
                framed = first != b"{"
                message = read_message(self.rfile, first) if framed else json.loads(first + self.rfile.readline(MAX_MESSAGE))
                result = self.server.gateway.dispatch(message, framed=framed, private=self.server.private)
                reply = {"ok": True, "state": result}
            except (EOFError, ConnectionError, TimeoutError):
                return
            except (OSError, KeyError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
                reply = {"ok": False, "error": str(exc)}
            try:
                self.wfile.write(encode(reply) if framed else json.dumps(reply, allow_nan=False).encode() + b"\n")
            except (ConnectionError, TimeoutError):
                return
            if not framed:
                return


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("--public-frames", type=Path)
    parser.add_argument("--scene-socket", type=Path)
    args = parser.parse_args()
    if args.public_frames:
        args.public_frames.mkdir(exist_ok=True)
    gateway = Gateway(args.socket.with_name("sim.sock"), args.public_frames)
    with Server(str(args.socket), Handler) as server:
        server.gateway, server.private = gateway, False
        args.socket.chmod(0o600)
        try:
            if args.scene_socket:
                with Server(str(args.scene_socket), Handler) as scene:
                    scene.gateway, scene.private = gateway, True
                    args.scene_socket.chmod(0o600)
                    threading.Thread(target=scene.serve_forever, daemon=True).start()
                    try:
                        server.serve_forever()
                    finally:
                        scene.shutdown()
            else:
                server.serve_forever()
        finally:
            args.socket.unlink(missing_ok=True)
            if args.scene_socket:
                args.scene_socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
