"""Run OpenRUA's native Codex coding-agent session against any RoboDojo task."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openrua.agents.base import read_api_key
from openrua.agents.conversation import Conversation
from openrua.plugins.agents.codex_conversation import CodexConversation
from openrua.sessions.core import Session, initial_state
from openrua.sessions.execution import Execution, StdioTransport
from openrua.sessions.store import SQLiteStore

from robodojo_rua.agent.prompts import build_codex_task_prompt, build_workspace_guide
from robodojo_rua.agent.sandbox import connect_gateway, model_gateway, sandbox_command
from robodojo_rua.agent.setup_codex import write_chatgpt_profile, write_profile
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


def task_prompt(tool, socket, run_dir, seconds, camera_names, initial_obs, *,
                has_perception=False, include_task_skill=True):
    return build_codex_task_prompt(
        tool, socket, run_dir, seconds, camera_names, initial_obs,
        has_perception=has_perception, include_task_skill=include_task_skill,
    )


def _stage_workspace(
    run_dir: Path,
    tool: Path,
    socket: Path,
    head_frame: Path,
    *,
    perception_socket: Path | None = None,
) -> Path:
    """Install the modular non-privileged manipulation workspace library and initial pixel-grid overlay."""
    template_dir = Path(__file__).resolve().parent / "workspace_template"
    for mod in (
        "arx5_kinematics.py",
        "view_geometry.py",
        "perception_tools.py",
        "robot_motion.py",
        "robot_vision.py",
        "task_primitives.py",
        "robot_tools.py",
    ):
        src = template_dir / mod
        if src.is_file():
            shutil.copyfile(src, run_dir / mod)
    shutil.copyfile(ROOT / "robodojo_rua/bridge/rpc.py", run_dir / "robot_rpc.py")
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
              perception_socket=None, views=None, practice=False,
              effort="low", proxy_mode=False, include_task_skill=True):
    protocol = HostCodexConversation(
        model, effort=effort,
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
    grid = _stage_workspace(
        workspace, tool, public_socket, head_frame, perception_socket=perception_socket
    )
    (workspace / "GUIDE.md").write_text(
        build_workspace_guide(
            tool, public_socket, Path("/workspace"), initial_observation,
            has_perception=has_perception, include_task_skill=include_task_skill,
        )
    )
    camera_images = [("head with 40px pixel grid", Path("/workspace") / grid.name)]
    protocol.initial_images = [frame for _, frame in camera_images]
    argv = sandbox_command(
        ROOT, workspace, profile, frames, socket, model_socket,
        perception_socket=perception_socket, views=views, proxy_mode=proxy_mode,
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
    prompt = task_prompt(
        tool, public_socket, Path("/workspace"), seconds, camera_names, initial_observation,
        has_perception=has_perception, include_task_skill=include_task_skill,
    )

    if practice:
        prompt += ("\n\nThis is a practice episode. Record confirmed failure mechanisms, visual checks, "
                   "and layout-independent corrections in /workspace/practice-notes.md as you go. "
                   "Save before a final action that may end the episode.")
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
                    if (not stopped and turn["status"] == "running"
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
        source = hashlib.sha256()
        files = [ROOT / "tasks.yaml", ROOT / "run-task.sh",
                 *sorted((ROOT / "robodojo_rua").rglob("*.py")),
                 *sorted((ROOT / "robodojo_rua/agent/skills").glob("*.md"))]
        for path in files:
            source.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
        report = {
            "source_sha256": source.hexdigest(), "renderer": state.get("renderer"),
            "requested_depth_backend": os.getenv("RUA_EFFECTIVE_DEPTH_BACKEND", "auto") if perception_socket else "disabled",
            "task_skill_enabled": include_task_skill,
            "episode_end": bool(state.get("episode_end")), "task": state["task"],
            "seed": state["seed"],
            "layout": state["layout"],
            "mode": "openrua_codex",
            "model": model,
            "effort": effort,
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
    parser.add_argument("--auth", choices=("api-key", "chatgpt"), default="api-key")
    parser.add_argument("--key-file", type=Path, default=None)
    parser.add_argument("--codex-home", type=Path, default=None)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--task", default="hang_mugs")
    parser.add_argument("--practice", action="store_true", help="Write task practice notes in this run workspace")
    parser.add_argument("--no-task-skill", action="store_true", help="Load only core.md without per-task skill/experience")
    parser.add_argument("--seconds", type=float, default=240)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--effort", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--base-url", default="https://api.deepseek.com/")
    parser.add_argument("--perception-socket", type=Path, default=None)
    args = parser.parse_args()
    task_name = resolve_task(args.task)
    run_dir = args.run_dir.resolve(strict=True)
    perception_socket = args.perception_socket.resolve(strict=True) if args.perception_socket else None
    if args.auth == "api-key":
        if args.key_file is None:
            parser.error("--key-file is required when --auth api-key")
        key = read_api_key(args.key_file)
    else:
        key = None
        codex_home = (args.codex_home or (ROOT / ".runtime/codex-auth")).resolve(strict=True)
    with TemporaryDirectory(prefix="codex-", dir=ROOT / ".runtime") as directory:
        profile = Path(directory)
        model_socket = args.socket.parent / "model.sock"
        if args.auth == "chatgpt":
            write_chatgpt_profile(profile, codex_home, model=args.model, effort=args.effort)
            views = None
            gateway = connect_gateway(model_socket)
            proxy_mode = True
        else:
            write_profile(profile, ROOT / ".runtime/models.json", "local", mount=Path("/profile"),
                          model=args.model, base_url="http://127.0.0.1:8000/v1", effort=args.effort)
            views = run_dir / "model-views"
            views.mkdir(exist_ok=True)
            gateway = model_gateway(model_socket, args.base_url, key, views=views)
            proxy_mode = False
        try:
            asyncio.run(run(
                run_dir, profile, args.socket.resolve(strict=True),
                task_name, args.seconds, args.model, model_socket,
                perception_socket=perception_socket, views=views, practice=args.practice,
                effort=args.effort, proxy_mode=proxy_mode, include_task_skill=not args.no_task_skill,
            ))
        finally:
            gateway.shutdown()
            gateway.server_close()
            model_socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
