"""Serve one native RoboDojo episode in the Isaac Sim environment."""

import argparse
from bisect import bisect_right
from contextlib import ExitStack
from functools import partial
import json
import math
import os
from pathlib import Path
import signal
import socketserver
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robodojo_rua.agent.task_registry import get_task_spec, resolve_task
from robodojo_rua.bridge.ipc import MAX_MESSAGE
from robodojo_rua.sim import wrist_ik


class LocalPolicy:
    """Native eval lifecycle for a policy driven by the bridge."""

    def __init__(self, **kwargs):
        pass

    def call(self, func_name):
        if func_name != "reset":
            raise ValueError(f"Unsupported policy lifecycle call {func_name!r}")

    def close(self):
        pass


class Bridge:
    def __init__(self, env, run_dir, task, seed, layout, max_actions, renderer, record_seconds, pickup_only=False):
        self.env = env
        self.run_dir = run_dir
        self.task = task
        self.seed, self.layout = seed, layout
        self.done = False
        env_step_lim = int(getattr(env, "step_lim", 1100))
        self.step_lim = env_step_lim
        self.max_actions = env_step_lim if max_actions <= 0 else min(max_actions, env_step_lim)
        self.renderer = renderer
        self.record_seconds = record_seconds
        self.pickup_only = pickup_only
        self.lift_audit = []
        self.placement = None
        self.snapshot = None
        self.initial_robot = None
        self.grip_commands = {}
        self.last_pose_targets = {}
        spec = get_task_spec(task)
        self.requires_home = bool(spec and spec.requires_return_home)
        self.max_score = 0.0
        self.detailed_instruction = (
            env.gen_detailed_instruction(0) if hasattr(env, "gen_detailed_instruction") else None
        )
        self.video_cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
        self.video_started = None
        self.video_ended = None
        self.video_next_frame = 0.0
        self.video_frame_count = 0
        self.video_frame_times = []
        self.video_capture_count = 0
        self.video_latest = {}
        self.video_frame_dir = run_dir / "video_frames"
        self.video_output_dir = run_dir / "video_output_frames"
        if not renderer:
            for camera in self.video_cameras:
                (self.video_frame_dir / camera).mkdir(parents=True, exist_ok=True)
                (self.video_output_dir / camera).mkdir(parents=True, exist_ok=True)

    def record_snapshot(self, obs):
        if self.renderer:
            return
        from PIL import Image

        if self.video_started is None:
            self.video_started = time.monotonic()
        for camera in self.video_cameras:
            image = obs["vision"][camera]["color"]
            path = self.run_dir / f"video_{camera}_{self.video_capture_count:04d}.jpg"
            Image.fromarray(image).save(path, quality=94)
            self.video_latest[camera] = path
        self.video_capture_count += 1

    def record_tick(self):
        if self.video_started is None:
            return
        now = time.monotonic()
        if now < self.video_next_frame:
            return
        self.video_next_frame = now + 1.0
        obs = self.env.get_obs_batch(env_idx_list=[0], last_frame=True)[0]
        self.record_snapshot(obs)
        for camera, source in self.video_latest.items():
            destination = self.video_frame_dir / camera / f"{self.video_frame_count:04d}.jpg"
            os.link(source, destination)
        self.video_frame_times.append(time.monotonic())
        self.video_frame_count += 1

    def finish_recording(self):
        if self.renderer or self.video_started is None:
            return
        self.record_tick()
        if not self.video_frame_times:
            return
        self.video_ended = time.monotonic()
        captured_frames = self.video_frame_count
        target_frames = max(1, math.ceil(self.record_seconds or (self.video_ended - self.video_started)))
        started = self.video_frame_times[0]
        for index in range(target_frames):
            sample_time = started + index
            source_index = min(max(0, bisect_right(self.video_frame_times, sample_time) - 1), captured_frames - 1)
            for camera in self.video_cameras:
                source = self.video_frame_dir / camera / f"{source_index:04d}.jpg"
                destination = self.video_output_dir / camera / f"{index:04d}.jpg"
                if not destination.exists():
                    os.link(source, destination)
        output = self.run_dir / f"{self.task}_continuous_3view.mp4"
        command = ["ffmpeg", "-y", "-loglevel", "warning"]
        for camera in self.video_cameras:
            command += ["-framerate", "1", "-i", str(self.video_output_dir / camera / "%04d.jpg")]
        command += [
            "-filter_complex", "[0:v][1:v][2:v]hstack=inputs=3:shortest=1[v]",
            "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-r", "1", "-frames:v", str(target_frames),
            "-movflags", "+faststart", str(output),
        ]
        with (self.run_dir / "video-encode.log").open("w") as log:
            subprocess.run(command, check=True, timeout=180, stdout=log, stderr=subprocess.STDOUT)
        metadata = {
            "file": output.name,
            "fps": 1,
            "frame_count": target_frames,
            "duration_s": target_frames,
            "captured_frame_count": captured_frames,
            "captured_duration_s": round(self.video_ended - self.video_started, 3),
            "padded_duration_s": round(max(0, target_frames - 1 - (self.video_frame_times[-1] - started)), 3),
            "retimed_from_capture_timestamps": True,
            "cameras": list(self.video_cameras),
            "layout": "horizontal head, left wrist, right wrist",
            "sampling": "RTX camera render and read once per wall-clock second",
        }
        (self.run_dir / "video-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def capture(self, operation):
        from PIL import Image

        env = self.env
        obs = env.get_obs_batch(env_idx_list=[0], last_frame=True)[0]
        self.record_snapshot(obs)
        state = {name: [float(value) for value in values] for name, values in obs["state"].items()}
        if self.snapshot is None:
            self.initial_robot = state
        step = env.take_action_cnt[0]
        frame = f"cam_head_{step:04d}.png"
        image_path = self.run_dir / frame
        if not image_path.exists():
            if self.renderer:
                self.render_software(image_path)
            else:
                Image.fromarray(obs["vision"]["cam_head"]["color"]).save(image_path)
        vision = obs.get("vision", {}).get("cam_head", {})
        camera = {}
        for name in ("intrinsic_matrix", "extrinsic_matrix", "shape"):
            if name in vision:
                value = vision[name]
                camera[name] = value.tolist() if hasattr(value, "tolist") else value
        if "extrinsic_matrix" in camera:
            camera["extrinsic_convention"] = "USD camera-to-world, +X right, +Y up, -Z forward"
        if not self.renderer:
            wrist_cameras = {}
            for side in ("left", "right"):
                wvis = obs.get("vision", {}).get(f"cam_{side}_wrist", {})
                wcam = {}
                for name in ("intrinsic_matrix", "extrinsic_matrix", "shape"):
                    if name in wvis:
                        value = wvis[name]
                        wcam[name] = value.tolist() if hasattr(value, "tolist") else value
                if wcam:
                    wcam["extrinsic_convention"] = "USD camera-to-world, +X right, +Y up, -Z forward"
                    wrist_cameras[side] = wcam
            if wrist_cameras:
                camera["wrist_cameras"] = wrist_cameras
        table = env.scene_manager.config.get("env0", {}).get("Table")
        if table is not None:
            camera["table_surface_z"] = float(table["default_pos"][2] + table["scale"][2] / 2)
        score = float(env.reward_manager.get_score()[0])
        self.max_score = max(self.max_score, score)
        # Upper bound for the current two-arm clearance sequence plus the joint return.
        home_steps = 0
        if self.requires_home:
            home_steps = 24
            for arm in ("left", "right"):
                _, y, z = state[f"{arm}_ee_pose"][:3]
                if y > -0.28:
                    home_steps += 8 if z < 1.045 else 0
                    home_steps += 6 if z < 1.090 else 0
        self.snapshot = {
            "task": self.task,
            "instruction": env.gen_instruction(0),
            "detailed_instruction": self.detailed_instruction,
            "seed": self.seed,
            "layout": self.layout,
            "step": step,
            "max_actions": self.max_actions,
            "step_lim": self.step_lim,
            "home_reserve_steps": home_steps,
            "operation": operation,
            "frame": frame,
            "renderer": "blender-cpu" if self.renderer else "isaacsim-rtx",
            "episode_end": bool(env.end_flag[0]),
            "episode_success": bool(env.end_flag[0] and env.success[0]),
            "score": score,
            "max_score": self.max_score,
            "camera": camera,
            "initial_robot": self.initial_robot,
            "grip_commands": self.grip_commands.copy(),
            "robot": state,
        }
        if not self.renderer:
            self.snapshot["wrist_frames"] = {
                side: self.video_latest[f"cam_{side}_wrist"].name for side in ("left", "right")
            }
        with (self.run_dir / "bridge.jsonl").open("a") as audit:
            print(json.dumps(self.snapshot, allow_nan=False), file=audit)
        if self.snapshot["episode_end"] or step >= self.max_actions:
            (self.run_dir / "episode-ended").touch()
        if self.pickup_only:
            self.record_object_positions(step, frame)
        if self.placement is not None:
            self.placement.capture(self.snapshot)
        return self.snapshot

    def record_object_positions(self, step, frame):
        layout = self.env.scene_manager.layout_manager
        objects = {}
        for record in layout.get_layout_records(0, "Rigid"):
            name = record["inst_name"]
            position, _ = layout.get_instance_pose(0, inst_name=name)
            objects[name] = [float(value) for value in position]
        self.lift_audit.append({"step": step, "frame": frame, "objects": objects})

    def render_software(self, image_path):
        from isaacsim.core.utils.stage import get_current_stage

        self.env.physics_interface.update_transformations(False, True)
        stage = get_current_stage()
        stage_path = self.run_dir / f"{image_path.stem}.usdc"
        stage.Flatten().Export(str(stage_path))
        render_script = Path(__file__).with_name("render_cpu.py")
        with (self.run_dir / "renderer.log").open("a") as log:
            subprocess.run(
                [str(self.renderer), str(render_script), str(stage_path), str(image_path)],
                check=True, timeout=180, stdout=log, stderr=subprocess.STDOUT,
            )
        stage_path.unlink()
        if not image_path.is_file():
            raise RuntimeError("CPU renderer did not write the camera frame")

    def apply(self, side, command):
        env = self.env
        if env.take_action_cnt[0] >= self.max_actions:
            raise ValueError("Motion budget reached")
        if env.end_flag[0]:
            raise ValueError("Episode has ended")
        state = self.snapshot["robot"]
        action = {
            name: values.copy() for name, values in state.items() if name.endswith("_joint_state")
        }
        for arm, opening in self.grip_commands.items():
            action[f"{arm}_ee_joint_state"] = [opening]
        if command in ("open", "close"):
            action[f"{side}_ee_joint_state"] = [float(command == "open")]
        elif command in ("j1p", "j1m", "j2p", "j2m"):
            joints = action[f"{side}_arm_joint_state"]
            joints[int(command[1]) - 1] += math.radians(5 if command[2] == "p" else -5)
        else:
            raise ValueError("Unknown motion command")
        env.take_action(action)
        self.grip_commands = {arm: float(action[f"{arm}_ee_joint_state"][0]) for arm in ("left", "right")}
        self.last_pose_targets.clear()
        return self.capture(f"{side}_{command}")

    def apply_action(self, action):
        env = self.env
        if env.take_action_cnt[0] >= self.max_actions:
            raise ValueError("Motion budget reached")
        if env.end_flag[0]:
            raise ValueError("Episode has ended")
        env.validate_action_dict(action)
        pose_keys = {f"{side}_ee_pose" for side in ("left", "right")}
        joint_keys = {f"{side}_arm_joint_state" for side in ("left", "right")}
        gripper_keys = {f"{side}_ee_joint_state" for side in ("left", "right")}
        keys = set(action)
        has_poses = pose_keys <= keys
        has_joints = joint_keys <= keys
        if has_poses == has_joints or not gripper_keys <= keys:
            raise ValueError("Action needs one complete arm target type and both gripper values")
        if not all(math.isfinite(float(value)) for values in action.values() for value in values):
            raise ValueError("Action values must be finite")
        checked, targets = wrist_ik.prepare(env.robot_manager, self.snapshot["robot"], self.grip_commands,
                                         action, self.last_pose_targets)
        env.take_action(checked)
        self.last_pose_targets = targets
        self.grip_commands = {arm: float(action[f"{arm}_ee_joint_state"][0]) for arm in ("left", "right")}
        return self.capture("action")

    def dispatch(self, operation, action=None):
        if operation == "observe":
            return self.snapshot
        if operation == "placement_truth" and self.placement is not None and self.placement.live:
            return self.placement.latest
        if operation == "act":
            if action is None:
                raise ValueError("Action is required")
            return self.apply_action(action)
        if operation == "finish":
            self.done = True
            return self.snapshot
        side, _, command = operation.partition("_")
        if side not in ("left", "right"):
            raise ValueError("Unknown operation")
        return self.apply(side, command)

    def serve(self, endpoint):
        def stop_handler(*_):
            self.done = True

        signal.signal(signal.SIGTERM, stop_handler)
        signal.signal(signal.SIGINT, stop_handler)

        self.capture("initial")
        with socketserver.UnixStreamServer(str(endpoint), partial(Handler, self)) as server:
            endpoint.chmod(0o600)
            server.timeout = 1.0
            try:
                while not self.done:
                    server.handle_request()
                    self.record_tick()
            finally:
                endpoint.unlink(missing_ok=True)
                if self.placement is not None:
                    self.placement.finish()
                if self.lift_audit:
                    with (self.run_dir / "lift-audit.jsonl").open("w") as audit:
                        for sample in self.lift_audit:
                            print(json.dumps(sample, allow_nan=False), file=audit)
        self.finish_recording()
        self.env.success[0] = self.snapshot["episode_success"]


class Handler(socketserver.StreamRequestHandler):
    def __init__(self, bridge, *args):
        self.bridge = bridge
        super().__init__(*args)

    def handle(self):
        self.connection.settimeout(60)
        try:
            message = json.loads(self.rfile.readline(MAX_MESSAGE))
            reply = {"ok": True, "state": self.bridge.dispatch(message["operation"], message.get("action"))}
        except (ValueError, KeyError, TypeError) as exc:
            reply = {"ok": False, "error": str(exc)}
        self.wfile.write(json.dumps(reply, allow_nan=False).encode() + b"\n")


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodojo", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--task", default="hang_mugs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout", type=int, default=0)
    parser.add_argument("--max-actions", type=int, default=0, help="0 uses the task's native step_lim")
    parser.add_argument("--pickup-only", action="store_true")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--truth-placement", action="store_true")
    placement.add_argument("--blind-placement", action="store_true")
    parser.add_argument("--record-seconds", type=float, default=0.0)
    parser.add_argument("--cpu-renderer", type=Path, help="Python with the bpy package")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    task_name = resolve_task(args.task)
    repo = args.robodojo.resolve()
    run_dir = args.run_dir.resolve()
    endpoint = args.socket.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(repo), str(repo / "XPolicyLab")]
    os.chdir(run_dir)
    os.environ["ROBODOJO_RUN_ID"] = run_dir.name
    args.headless = True
    args.enable_cameras = args.cpu_renderer is None
    if args.cpu_renderer:
        args.cpu_renderer = args.cpu_renderer.absolute()
        if not args.experience:
            args.experience = "isaaclab.python.headless.kit"
        args.kit_args += (
            " --/renderer/enabled="
            " --/exts/omni.kit.viewport.window/startup/disableWindowOnLoad=true"
            " --enable isaacsim.sensors.camera --enable isaacsim.replicator.behavior"
            " --enable omni.kit.primitive.mesh"
        )

    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    if args.enable_cameras:
        add_zero_delay_kit_args(args)
    app = AppLauncher(args).app
    try:
        from omegaconf import OmegaConf

        from env.camera_manager.capture import tiled_capture_manager
        from env.environment.base_env import BaseEnv
        from env.scene_manager.objects.table import Table
        from env.scene_manager.scene_manager import SceneManager
        from src.eval_client import eval_env
        from task.RoboDojo import task_registry
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization

        config_dir = repo / "env_cfg"
        eval_cfg = load_yaml(config_dir / "arx_x5.yml")
        eval_cfg.update(task_name=task_name, num_envs=1, seed=args.seed, policy_name="openrua_codex")
        eval_cfg["observation"]["vision"]["intrinsic_matrix"] = True
        eval_cfg["observation"]["vision"]["extrinsic_matrix"] = True
        parts = {
            name: load_yaml(config_dir / name / f"{file}.yml")
            for name, file in eval_cfg["config"].items()
        }
        parts["task_env"] = load_yaml(task_registry.task_config_path(repo / "task/RoboDojo/config", task_name))
        parts["eval_cfg"] = eval_cfg
        parts["deploy_cfg"] = {"policy_name": "openrua_codex", "port": 0}
        cfg = OmegaConf.create(parts)
        cfg.sim.scene.num_envs = 1
        cfg.sim.seed = [0]
        cfg.sim.device = args.device
        cfg = process_randomization(cfg)
        cfg, _ = process_config(cfg, task_name=task_name)
        cfg.camera.default_frequency = eval_cfg["observation"]["collect_freq"]
        for camera in list(cfg.camera):
            if camera not in ("cam_head", "annotator", "default_frequency"):
                del cfg.camera[camera]

        class NoRTXCapture(tiled_capture_manager.TiledCaptureManager):
            def reset(self):
                pass

            def step(self, env_ids=None, cam_ids=None):
                import numpy as np

                return [
                    {"rgb": [{"data": np.zeros((480, 640, 3), dtype=np.uint8)}]}
                    for _ in range(self.num_cams)
                ]

        def force_cpu_physics(manager, sim):
            native_setup_physics(manager, sim)
            manager.physics_interface.overwrite_gpu_setting(0)

        def load_fixed_scene(manager, sim):
            from isaacsim.core.utils.stage import get_current_stage
            from pxr import UsdGeom

            native_initialize_scene(manager, sim)
            manager.reload_lights(0)
            manager.reload_ground(0)
            manager.reload_room(0)
            table = manager.config["env0"].get("Table")
            if table:
                path = table["prim_path"]
                mesh = UsdGeom.Mesh.Define(get_current_stage(), path)
                mesh.CreatePointsAttr([
                    (-.5, -.5, -.5), (.5, -.5, -.5), (.5, .5, -.5), (-.5, .5, -.5),
                    (-.5, -.5, .5), (.5, -.5, .5), (.5, .5, .5), (-.5, .5, .5),
                ])
                mesh.CreateFaceVertexCountsAttr([4] * 6)
                mesh.CreateFaceVertexIndicesAttr([
                    3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4,
                    1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7,
                ])
                mesh.CreateSubdivisionSchemeAttr("none")
            with patch.object(manager, "delete_fixture_prims", lambda *_: None):
                manager.reload_table(0)
            manager.spawn_scene_objects(env_id=0, exclude_types=["articulation"])

        def keep_fixed_scene(manager, env_id, object_types=None):
            pass

        native_setup_physics = BaseEnv.setup_physics
        native_initialize_scene = SceneManager.initialize
        with ExitStack() as scope:
            scope.enter_context(patch.object(eval_env, "WsModelClient", LocalPolicy))
            if args.cpu_renderer:
                scope.enter_context(patch.object(tiled_capture_manager, "TiledCaptureManager", NoRTXCapture))
                scope.enter_context(patch.object(BaseEnv, "setup_physics", force_cpu_physics))
                scope.enter_context(patch.object(SceneManager, "initialize", load_fixed_scene))
                scope.enter_context(patch.object(SceneManager, "reload_env_scene", keep_fixed_scene))
                scope.enter_context(patch.object(Table, "relocate_offscreen", lambda _: None))
            env = eval_env.create_eval_env(cfg, app)
            try:
                if args.cpu_renderer:
                    env.obs_manager.render_for_capture = lambda: None
                env.reset(seed=[args.layout])
                if env.end_flag[0]:
                    raise RuntimeError("Selected layout is invalid")
                bridge = Bridge(
                    env, run_dir, task_name, args.seed, args.layout,
                    args.max_actions, args.cpu_renderer, args.record_seconds, args.pickup_only,
                )
                if args.truth_placement or args.blind_placement:
                    from robodojo_rua.sim.placement_truth import PlacementTruth

                    bridge.placement = PlacementTruth(env, run_dir, live=args.truth_placement)
                env.eval_one_episode = partial(bridge.serve, endpoint)
                env.run_eval()
            except BaseException:
                (run_dir / "simulator-error.log").write_text(traceback.format_exc())
                raise
            finally:
                env.close()
    except BaseException:
        (run_dir / "simulator-error.log").write_text(traceback.format_exc())
        app.close()
        raise
    else:
        app.close()


if __name__ == "__main__":
    main()
