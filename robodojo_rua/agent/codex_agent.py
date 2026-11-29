"""Run OpenRUA's native Codex coding-agent session against any RoboDojo task."""

import argparse
import asyncio
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openrua import agents
from openrua.agents.base import read_api_key
from openrua.agents.conversation import Conversation
from openrua.plugins.agents.codex_conversation import CodexConversation
from openrua.sessions.core import Session, initial_state
from openrua.sessions.execution import Execution, StdioTransport
from openrua.sessions.store import SQLiteStore

from robodojo_rua.agent.prompts import build_codex_task_prompt
from robodojo_rua.agent.sandbox import model_gateway, sandbox_command
from robodojo_rua.agent.setup_codex import write_profile
from robodojo_rua.agent.task_registry import resolve_task
from robodojo_rua.bridge.ipc import request


class HostCodexConversation(CodexConversation):
    """The entire app-server, including image and shell tools, runs inside bubblewrap."""

    def _start_turn(self, turn_id, text, skills=()):
        update = super()._start_turn(turn_id, text, skills)
        for frame in update.outbound:
            if frame.get("method") == "turn/start":
                frame["params"]["input"].extend(
                    {"type": "localImage", "path": str(path)}
                    for path in self.initial_images
                )
        return update


def pickup_prompt(tool, socket, run_dir, seconds, camera_names):
    return f"""Pick up one object in the RoboDojo simulator. Raise it at least 10 cm and finish holding it.
Time limit: {seconds:.0f} seconds. Initial camera images in order: {camera_names}.

Use the head image to identify the two small dolls below the white basket. The target is the blue
torso of the doll to the right of that pair (around pixel 173,252). Its visually projected initial
grasp xy is (-0.295,-0.142) m. On this fixed layout, run the complete first attempt below as your
first shell call. Work in {run_dir}. Wait for that command to finish before sending another action.

```sh
python3 - <<'PY'
import json
import math
from pathlib import Path
import subprocess

initial = json.loads(Path('initial-state.json').read_text())
x, y = -0.295, -0.142
q = [0.653281, -0.270598, 0.653281, 0.270598]
right = initial['robot']['right_ee_pose']

def move(z, opening, repeats):
    target = [x, y, z, *q]
    action = {{'left_ee_pose': target, 'right_ee_pose': right,
               'left_ee_joint_state': [opening], 'right_ee_joint_state': [1]}}
    for _ in range(repeats):
        state = json.loads(subprocess.check_output(
            [{str(tool)!r}, 'act', '--socket', {str(socket)!r}, '--action', json.dumps(action)]))
    measured = state['robot']['left_ee_pose']
    print(state['step'], measured, state['robot']['left_ee_joint_state'],
          state['frame'], state['wrist_frames']['left'], flush=True)
    alignment = abs(sum(a * b for a, b in zip(measured[3:], q)))
    if math.dist(measured[:3], target[:3]) > 0.015 or alignment < 0.999:
        raise SystemExit('Flange pose has not settled. Inspect the reported state.')

move(0.985, 1, 15)
move(0.945, 1, 8)
move(0.945, 0, 8)
move(1.075, 0, 14)
PY
```

The quaternion points the flange down and turns the jaw axis 45 degrees clockwise across the torso,
so a finger clears the head. The tool positions are world link6 flange positions, with the gripping
face 0.1501 m below the flange. Use view_image after the attempt on the final head and left wrist
paths from the output. Success requires seeing the doll suspended in the closed fingers.

If the first attempt misses, use the final head frame to choose a current torso pixel. With camera
position t=T[:3,3] and direction d=T[:3,:3] @ [(u-cx)/fx,(cy-v)/fy,-1], intersect t+d*(z-t[2])/d[2]
at z=table_surface_z+0.03 to update xy. Move open at clearance before descending, then close with the
flange stationary and lift closed. Use one small correction per attempt. Use robotctl on that exact
socket, view_image, initial-state.json and calculations. Report the final frame and keep a successful grasp closed.
"""


def smoke_prompt(tool, socket):
    return f"""Run one live integration check on the RoboDojo simulator.
1. Run {tool} observe --socket {socket} and read the resulting state.
2. Use view_image on the absolute path of the frame in this working directory.
3. Choose one arm with visible clearance based on the image. Jog its shoulder joint
   by exactly one 5-degree increment. Run {tool} OPERATION --socket {socket}
   with OPERATION chosen from left_j1p, left_j1m, right_j1p, right_j1m.
   After it returns, run {tool} observe --socket {socket} again and use view_image on the new frame.
4. Report the operation, the observed joint-angle change and one visual difference.
   This checks the live observation-action-observation chain. End after one motion.
Use only the robotctl and view_image tools for the check. Do not modify any files.
"""


def task_prompt(tool, socket, run_dir, seconds, camera_names, initial_obs, *, has_perception=False):
    return build_codex_task_prompt(
        tool, socket, run_dir, seconds, camera_names, initial_obs, has_perception=has_perception
    )


def _stage_workspace(
    run_dir: Path,
    tool: Path,
    socket: Path,
    head_frame: Path,
    *,
    perception_socket: Path | None = None,
) -> Path:
    """Install the non-privileged robot_tools.py & perception_tools.py starter library and initial pixel-grid overlay."""
    template_dir = Path(__file__).resolve().parent / "workspace_template"
    shutil.copyfile(template_dir / "robot_tools.py", run_dir / "robot_tools.py")
    if (template_dir / "arx5_kinematics.py").is_file():
        shutil.copyfile(template_dir / "arx5_kinematics.py", run_dir / "arx5_kinematics.py")
    if (template_dir / "perception_tools.py").is_file():
        shutil.copyfile(template_dir / "perception_tools.py", run_dir / "perception_tools.py")
    (run_dir / "_perception").mkdir(exist_ok=True)
    env_cfg = {"robotctl": str(tool), "socket": str(socket)}
    if perception_socket is not None:
        env_cfg["perception_socket"] = "/perception.sock"
    (run_dir / ".robot_env.json").write_text(json.dumps(env_cfg, indent=2) + "\n")

    grid_path = run_dir / "head_grid_0000.jpg"
    with Image.open(head_frame) as im:
        img = im.convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    for u in range(0, w, 40):
        draw.line([(u, 0), (u, h - 1)], fill=(0, 230, 80), width=1)
        draw.rectangle([(u + 1, 1), (u + 26, 13)], fill=(0, 0, 0))
        draw.text((u + 2, 2), str(u), fill=(0, 255, 100))
    for v in range(0, h, 40):
        draw.line([(0, v), (w - 1, v)], fill=(0, 230, 80), width=1)
        draw.rectangle([(1, v + 1), (26, v + 13)], fill=(0, 0, 0))
        draw.text((2, v + 2), str(v), fill=(0, 255, 100))
    img.save(grid_path, format="JPEG", quality=82)
    return grid_path


async def run(run_dir, profile, socket, task, seconds, model, model_socket, *,
              pickup_only=False, smoke_test=False, perception_socket=None):
    adapter = agents.get(str(ROOT / "config/codex-deepseek.yaml"))
    protocol = HostCodexConversation(
        model, effort=adapter.default_options["effort"],
        workspace="/workspace", permissions="never"
    )
    workspace = run_dir / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    frames = run_dir / "observations"
    initial_observation = request(socket, "observe")
    if initial_observation["frame"].split("/")[:2] != ["", "frames"] or "score" in initial_observation:
        raise RuntimeError("Codex requires the public observation gateway")
    (workspace / "initial-state.json").write_text(json.dumps(initial_observation))
    head_frame = frames / Path(initial_observation["frame"]).name
    tool = Path("/opt/robot/robotctl")
    public_socket = Path("/command.sock")
    has_perception = perception_socket is not None
    if not pickup_only and not smoke_test:
        grid = _stage_workspace(
            workspace, tool, public_socket, head_frame, perception_socket=perception_socket
        )
        camera_images = [("head with 40px pixel grid", Path("/workspace") / grid.name)]
    else:
        camera_images = [("head", Path(initial_observation["frame"]))]
    camera_images.extend((f"{side} wrist", Path(name)) for side, name in
                         initial_observation.get("wrist_frames", {}).items())
    protocol.initial_images = [frame for _, frame in camera_images]
    argv = sandbox_command(
        ROOT, workspace, profile, frames, socket, model_socket, perception_socket=perception_socket
    )
    connection = Conversation(argv, protocol)
    store = SQLiteStore(run_dir / "conversation.sqlite", initial_state())
    execution = Execution(
        Session(store),
        connection,
        lambda: StdioTransport.start(connection.argv, run_dir / "codex.stderr.log", cwd=run_dir),
        run_dir / "codex.owner.lock",
    )
    camera_names = ", ".join(name for name, _ in camera_images)
    if pickup_only:
        prompt = pickup_prompt(tool, public_socket, Path("/workspace"), seconds, camera_names)
    elif smoke_test:
        prompt = smoke_prompt(tool, public_socket)
    else:
        prompt = task_prompt(
            tool, public_socket, Path("/workspace"), seconds, camera_names, initial_observation,
            has_perception=has_perception,
        )

    started = time.monotonic()
    timed_out = False
    stopped = False
    private_socket = socket.with_name("sim.sock")
    turn = {"status": "unknown"}
    try:
        await execution.start()
        message = await execution.command(
            "enqueue", client_id=f"robodojo-{task}", request_id=task, text=prompt
        )
        try:
            async with asyncio.timeout(seconds):
                while True:
                    snapshot = store.snapshot()["state"]
                    if snapshot["paused"] and not snapshot["connected"]:
                        raise RuntimeError(snapshot["pause_reason"])
                    turn = next(item for item in snapshot["messages"] if item["id"] == message["id"])
                    if turn["status"] not in {"queued", "dispatching", "running"}:
                        break
                    # Smoke checks intentionally inspect the final frame after their single jog.
                    if (not smoke_test and not stopped and turn["status"] == "running"
                            and (run_dir / "episode-ended").exists()):
                        await execution.command("interrupt", message_id=message["id"])
                        stopped = True
                    await asyncio.sleep(0.5)
        except TimeoutError:
            timed_out = True
        native = []
        cursor = 0
        with (run_dir / "codex.events.jsonl").open("w") as journal:
            while batch := store.events(after=cursor):
                for event in batch:
                    print(json.dumps(event, ensure_ascii=False), file=journal)
                    if event["kind"] == "agent_event":
                        native.append(event["data"])
                cursor = batch[-1]["seq"]
        finished = [event for event in native if event["kind"] == "turn_finished"]
        state = request(private_socket, "observe")
        report = {
            "task": state["task"],
            "seed": state["seed"],
            "layout": state["layout"],
            "mode": "pickup_only" if pickup_only else "smoke" if smoke_test else "openrua_codex",
            "model": model,
            "agent_timeout_s": seconds,
            "elapsed_s": round(time.monotonic() - started, 3),
            "timed_out": timed_out,
            "turn_status": turn["status"],
            "step": state["step"],
            "max_actions": state.get("max_actions"),
            "score": state["score"],
            "max_score": state.get("max_score", state["score"]),
            "episode_success": state["episode_success"],
            "final_frame": state["frame"],
        }
        (run_dir / "task-result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        if not timed_out and not (stopped and turn["status"] == "interrupted") and (turn["status"] != "completed" or not finished):
            raise RuntimeError(f"Codex turn ended with status {turn['status']}")
        for event in native:
            data = event["data"]
            if event["kind"] == "item" and data["kind"] == "message" and data["phase"] == "completed":
                print(data["text"])
    finally:
        await execution.close()
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--task", default="hang_mugs")
    parser.add_argument("--pickup-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--seconds", type=float, default=240)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--base-url", default="https://api.deepseek.com/")
    parser.add_argument("--perception-socket", type=Path, default=None)
    args = parser.parse_args()
    task_name = resolve_task(args.task)
    run_dir = args.run_dir.resolve(strict=True)
    perception_socket = args.perception_socket.resolve(strict=True) if args.perception_socket else None
    key = read_api_key(args.key_file)
    with TemporaryDirectory(prefix="codex-", dir=ROOT / ".runtime") as directory:
        profile = Path(directory)
        write_profile(profile, ROOT / ".runtime/models.json", "local", mount=Path("/profile"),
                      model=args.model, base_url="http://127.0.0.1:8000/v1")
        model_socket = args.socket.parent / "model.sock"
        gateway = model_gateway(model_socket, args.base_url, key)
        try:
            asyncio.run(run(
                run_dir, profile, args.socket.resolve(strict=True),
                task_name, args.seconds, args.model, model_socket,
                pickup_only=args.pickup_only, smoke_test=args.smoke_test,
                perception_socket=perception_socket,
            ))
        finally:
            gateway.shutdown()
            gateway.server_close()
            model_socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
