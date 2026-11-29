"""Run any RoboDojo task with DeepSeek and a restricted, truth-isolated set of robot tools."""

import argparse
import base64
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
import json
import math
from pathlib import Path
import signal
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image
from openrua.agents.base import read_api_key

from robodojo_rua.agent.prompts import build_direct_task_prompt
from robodojo_rua.agent.task_registry import resolve_task
from robodojo_rua.bridge.ipc import request


PICKUP_PROMPT = """Use the robot tools to choose and pick up one object in the tabletop scene. Lift it at
least 10 cm and finish holding it. The initial images are head, left wrist and right wrist, in order.
Select a reachable object and a narrow, visible part to pinch. Use the cameras to decide the target.
Make your first tool call attempt_pick with your chosen head pixel, arm, jaw height and yaw. It runs
the skill's approach, descent, stationary close and lift. Judge the resulting images, then use
observe, project_head, or move for a targeted correction if needed.

The X5 move tool takes the world pose of link6, in meters and quaternion wxyz. The center of the
gripping face is 0.1501 m along link6 +X. With link6 pointing down, add this distance to the desired
jaw height to get link6 z. The downward wrist quaternion is [0.5,-0.5,0.5,0.5], with jaws opening
along world X. You can compose a world-Z yaw with this to align across the object's narrow axis.
Opening is 1 for open and 0 for closed. Each tool call can run several identical controller steps.
Use measured pose and opening to check arrival before switching phases.

Use the head intrinsics and USD camera-to-world calibration to estimate XY. For pixel (u,v), form
the camera ray [(u-cx)/fx,(cy-v)/fy,-1], transform it by the rotation of T, and start at T[:3,3].
Intersect with a height you estimate from the images. On the X5, the folded home flange is about
0.16 m above its mounting plane. Use the measured home flange z and the view of the mount to
estimate the support plane in world coordinates. The project_head tool does the ray arithmetic.
Use the wrist image during the approach to refine your estimate. Open above the target, descend
vertically in stages, close at a fixed pose, then lift at fixed XY and orientation with the jaws
closed. If the object slips or the finger contacts an edge, retreat and adjust one factor at a time.
Work promptly, choose a concrete first approach, and use the remaining time to correct misses.
Use a fresh camera image to confirm suspension and briefly report the result. Keep a successful
grasp closed. Your initial time budget is {seconds:.0f} seconds.
"""

PLACEMENT_PROMPT = """This is a ground-truth-assisted RoboDojo assessment. Use a gripper to pick up
one of the small blue-clothed bears and release it inside the LEFT white basket, labeled basket0.
You have at most {seconds:.0f} seconds. The images are head, left wrist, right wrist. The state
contains all current object and basket poses and bounding boxes, rigid velocities, robot state,
table height, and the measured placement assessment. Position and flange coordinates are in meters.

The proven first grasp for the inner left bear (label cat2_1) on this layout uses the left arm.
At the original pose aim the grip at world (-0.295,-0.142,0.795), with yaw -45 degrees. If the
bear moves, shift the grip by its live position change, or choose a new grasp from its box and image.
Call pick_world for that first grasp. It moves open, descends, closes without moving, and lifts.
On a successful lift, immediately call place_left for the same arm and object. It transports
while closed, lowers into the basket, opens, and retreats. Check live bear_placement after each
attempt. If needed, use move to correct a stalled phase or adjust the grasp and try again.
The move tool targets the world link6 flange in wxyz order. For a downward orientation, the jaw
center is 0.1501 m below link6. Close is 0 and open is 1. Finish when placement passed is true.
"""

VISION_PLACEMENT_PROMPT = """Pick up a small blue-clothed bear with a gripper and release it inside the
leftmost basket. You have {seconds:.0f} seconds. Initial images are head, left wrist, right wrist.
Choose the bear, arm, grip pixel, height, and orientation from the camera views. Prefer an arm
on the same side as the destination and a clear grip across the torso with the fingers clear of
the head and nearby objects. Start with attempt_pick. If it misses, correct based on fresh images.

The geometry below describes the robot and cameras. Units are meters and world wxyz quaternions.
The X5 tool point is 0.1501 m along link6 +X. Its folded home flange is about 0.16 m above its
mounting plane. The downward wrist quaternion is [0.5, -0.5, 0.5, 0.5] (jaws open along world X).
From the initial robot state and the images, estimate the tabletop and the grip height. Choose a
grip height suitable for the part of the object you pinch. attempt_pick projects the chosen head
pixel at your estimated jaw height. For separate projection, use project_head with your own plane z.
The pickup sequence approaches open, descends, closes at a stationary pose and lifts closed.

Confirm in the returned images that the bear followed the jaws. Then call place_at_pixel with the
same arm, the head-image pixel at the center of the OPENING of the leftmost basket, and your
estimated world height of its rim. The tool holds closed, leans forward to extend reach, carries
above that estimated location, lowers, opens and retracts. Use the cameras to confirm the bear
remains inside after withdrawal. Stop after confirmed placement and briefly report the outcome.
No scoring feedback will be available during the run.
"""


def function(name, description, properties):
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}


VIEWS = ("none", "head", "left_wrist", "right_wrist", "all")
VIEW = {"type": "string", "enum": list(VIEWS)}
NUMBER = {"type": "number"}
ARM = {"type": "string", "enum": ["left", "right"]}
STEPS_SCHEMA = {"type": "integer", "minimum": 1, "maximum": 18}

BASE_TOOLS = [
    function("attempt_pick", "Run one top-down pickup using your selected head pixel, estimated world jaw height, arm, and yaw. Returns head and working wrist RGB.",
             {"arm": ARM, "u": NUMBER, "v": NUMBER, "jaw_z": NUMBER, "yaw_deg": NUMBER}),
    function("observe", "Read proprioception and selected current RGB cameras.", {"view": VIEW}),
    function("project_head", "Intersect a calibrated pixel ray with a world Z plane you estimate.",
             {"u": NUMBER, "v": NUMBER, "plane_z": NUMBER}),
    function("move", "Send one arm a repeated absolute flange target. The other arm holds its pose.", {
        "arm": ARM,
        "x": NUMBER, "y": NUMBER, "z": NUMBER,
        "qw": NUMBER, "qx": NUMBER, "qy": NUMBER, "qz": NUMBER,
        "opening": NUMBER, "steps": STEPS_SCHEMA, "view": VIEW,
    }),
]
BASE_TOOL_FIELDS = {tool["name"]: set(tool["parameters"]["required"]) for tool in BASE_TOOLS}
ROBOT_FIELDS = tuple(f"{arm}_{field}" for arm in ("left", "right")
                     for field in ("ee_pose", "ee_joint_state"))
CAMERA_FIELDS = ("intrinsic_matrix", "extrinsic_matrix", "shape")


def remaining_steps(state):
    return max(0, (state.get("max_actions") or state["step_lim"]) - state["step"])


def observation(state):
    obs = {
        "step": state["step"],
        "max_actions": state.get("max_actions", state.get("step_lim")),
        "remaining_steps": remaining_steps(state),
        "home_reserve_steps": state.get("home_reserve_steps"),
        "available_views": ["head", *(f"{side}_wrist" for side in state.get("wrist_frames", {}))],
        "episode_end": state.get("episode_end", False),
        "robot": {name: state["robot"][name] for name in ROBOT_FIELDS},
        "head_calibration": {name: state["camera"][name] for name in CAMERA_FIELDS},
    }
    return obs


def text(value):
    return {"type": "input_text", "text": value if isinstance(value, str) else json.dumps(value, allow_nan=False)}


def read_camera(run_dir, frame):
    path = run_dir / frame
    if path.resolve().parent != run_dir or not frame.lower().endswith((".png", ".jpg")):
        raise ValueError("Invalid simulator camera frame")
    output = BytesIO()
    with Image.open(path) as image:
        image.convert("RGB").save(output, format="JPEG", quality=88)
    data = base64.b64encode(output.getvalue()).decode("ascii")
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + data, "detail": "auto"}


def images(run_dir, state, view):
    cameras = {"head": state["frame"]}
    cameras.update({f"{side}_wrist": path for side, path in state.get("wrist_frames", {}).items()})
    if view == "none":
        return []
    if view != "all" and view not in cameras:
        return [text({"unavailable_view": view, "available_views": list(cameras)})]
    selected = cameras if view == "all" else (view,)
    return [part for name in selected for part in (text(f"Camera: {name}"), read_camera(run_dir, cameras[name]))]


def number(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def quat_multiply(a, b):
    w, x, y, z = a
    p, q, r, s = b
    return [w*p-x*q-y*r-z*s, w*q+x*p+y*s-z*r, w*r-x*s+y*p+z*q, w*s+x*r-y*q+z*p]


def rotate_vector(quaternion, vector):
    inverse = [quaternion[0], *(-value for value in quaternion[1:])]
    return quat_multiply(quat_multiply(quaternion, [0, *vector]), inverse)[1:]


def tool_center(pose):
    return [p + d for p, d in zip(pose[:3], rotate_vector(pose[3:], [0.1501, 0, 0]))]


def normalize_pose(x, y, z, qw, qx, qy, qz):
    pose = [number(v) for v in (x, y, z, qw, qx, qy, qz)]
    norm = math.hypot(*pose[3:])
    if not 0.9 <= norm <= 1.1:
        raise ValueError("Supply a unit quaternion in wxyz order")
    return [*pose[:3], *(value / norm for value in pose[3:])]


class RobotTools:
    tools = BASE_TOOLS
    first_tool = "attempt_pick"
    passed = False

    def __init__(self, run_dir, socket, state, deadline):
        self.run_dir = run_dir
        self.socket = socket
        self.state = state
        self.deadline = deadline

    def remaining(self):
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("Episode time limit reached")
        return seconds

    def project_head(self, u, v, plane_z):
        k = self.state["camera"]["intrinsic_matrix"]
        t = self.state["camera"]["extrinsic_matrix"]
        ray = [(number(u) - k[0][2]) / k[0][0], (k[1][2] - number(v)) / k[1][1], -1]
        direction = [sum(a * b for a, b in zip(row, ray)) for row in t[:3]]
        if abs(direction[2]) < 1e-8:
            raise ValueError("Pixel ray is parallel to the requested plane")
        distance = (number(plane_z) - t[2][3]) / direction[2]
        if distance <= 0:
            raise ValueError("Plane intersection is behind the camera")
        return [row[3] + distance * d for row, d in zip(t, direction)]

    def stopped(self):
        return self.state.get("episode_end") or remaining_steps(self.state) == 0

    def step(self, action):
        if self.stopped():
            return False
        self.previous_robot = self.state["robot"]
        self.state = request(self.socket, "act", {"action": action}, timeout=min(self.remaining(), 60))
        return True

    def hold_action(self):
        action = {field: self.state["robot"][field] for field in ROBOT_FIELDS}
        for arm, opening in self.state.get("grip_commands", {}).items():
            action[f"{arm}_ee_joint_state"] = [opening]
        return action

    def move(self, arm, pose, opening, steps):
        action = self.hold_action()
        action[f"{arm}_ee_pose"] = pose
        action[f"{arm}_ee_joint_state"] = [opening]
        for _ in range(steps):
            if not self.step(action):
                return False

    def move_both(self, left_pose, left_opening, right_pose, right_opening, steps):
        action = {
            "left_ee_pose": left_pose,
            "right_ee_pose": right_pose,
            "left_ee_joint_state": [left_opening],
            "right_ee_joint_state": [right_opening],
        }
        for _ in range(steps):
            if not self.step(action):
                return False

    def visible_state(self):
        return observation(self.state)

    def reach(self, arm, target, opening, steps, pos_tol=0.018):
        self.move(arm, target, opening, steps)
        if self.stopped():
            return False
        measured = self.state["robot"][f"{arm}_ee_pose"]
        alignment = abs(sum(a * b for a, b in zip(measured[3:], target[3:])))
        return math.dist(measured[:3], target[:3]) <= pos_tol and alignment >= 0.998

    def attempt_pick(self, args):
        arm = args["arm"]
        if arm not in ("left", "right"):
            raise ValueError("Invalid arm")
        height, width, _ = self.state["camera"]["shape"]
        if not (0 <= number(args["u"]) < width and 0 <= number(args["v"]) < height):
            raise ValueError("Select a pixel within the head image")
        x, y, jaw_z = self.project_head(args["u"], args["v"], args["jaw_z"])
        return self.pick_world(arm, x, y, jaw_z, args["yaw_deg"])

    def pick_world(self, arm, x, y, jaw_z, yaw_deg):
        angle = math.radians(number(yaw_deg)) / 2
        c, s = math.cos(angle), math.sin(angle)
        quaternion = [(c - s) / 2, -(c + s) / 2, (c - s) / 2, (c + s) / 2]
        grasp_z = jaw_z + 0.1501
        phases = (("approach", 0.045, 1, 15, 0.018),
                  ("descend", 0, 1, 8, 0.025),
                  ("close", 0, 0, 8, 0.03),
                  ("lift", 0.13, 0, 14, 0.022))
        outcome = "motion sequence completed"
        for phase, dz, opening, steps, tol in phases:
            target = [x, y, grasp_z + dz, *quaternion]
            reached = self.reach(arm, target, opening, steps, pos_tol=tol)
            if reached and phase == "close":
                field = f"{arm}_ee_joint_state"
                grip = self.state["robot"][field][0]
                reached = grip < 0.95 and abs(grip - self.previous_robot[field][0]) < 0.02
            if not reached:
                outcome = f"{phase} pose did not settle"
                break
        return self.working_view(arm, outcome)

    def working_view(self, arm, outcome):
        return [text({"attempt": outcome, **self.visible_state()}),
                *images(self.run_dir, self.state, "head"), *images(self.run_dir, self.state, f"{arm}_wrist")]

    def lean_forward(self, arm, pose, pivot):
        displacement = [center - coordinate for center, coordinate in zip(pivot, pose[:3])]
        for degrees in (15, 30, 45, 55):
            angle = math.radians(degrees) / 2
            tilt = [math.cos(angle), math.sin(angle), 0, 0]
            quaternion = quat_multiply(tilt, pose[3:])
            offset = rotate_vector(tilt, displacement)
            target = [*(c - d for c, d in zip(pivot, offset)), *quaternion]
            if not self.reach(arm, target, self.hold_action()[f"{arm}_ee_joint_state"][0], 12):
                return False
        return True

    def dispatch(self, name, args):
        if name not in BASE_TOOL_FIELDS or not isinstance(args, dict) or args.keys() != BASE_TOOL_FIELDS[name]:
            raise ValueError("Unknown tool or invalid arguments")
        if name == "attempt_pick":
            return self.attempt_pick(args)
        if name == "project_head":
            return [text({"point_world": self.project_head(args["u"], args["v"], args["plane_z"])})]

        view = args["view"]
        if view not in VIEWS:
            raise ValueError("Invalid camera view")
        if name == "move":
            arm = args["arm"]
            steps = args["steps"]
            opening = number(args["opening"])
            if arm not in ("left", "right") or type(steps) is not int or not 1 <= steps <= 18 or not 0 <= opening <= 1:
                raise ValueError("Invalid arm, opening, or step count")
            pose = normalize_pose(*(args[key] for key in ("x", "y", "z", "qw", "qx", "qy", "qz")))
            self.move(arm, pose, opening, steps)
        return [text(self.visible_state()), *images(self.run_dir, self.state, view)]


class PlacementTools(RobotTools):
    first_tool = "pick_world"
    tools = [*BASE_TOOLS,
             function("pick_world", "Pick and lift using an explicit world position for the gripping face.",
                      {"arm": ARM, "x": NUMBER, "y": NUMBER, "jaw_z": NUMBER, "yaw_deg": NUMBER}),
             function("place_left", "Carry a securely lifted bear into the left basket, release and retreat.",
                      {"arm": ARM, "object_name": {"type": "string"}})]

    def visible_state(self):
        truth = request(self.socket, "placement_truth", timeout=min(self.remaining(), 30))
        self.passed = truth["passed"]
        return {**super().visible_state(), "simulator_truth": truth}

    def place_left(self, arm, name):
        truth = self.visible_state()["simulator_truth"]
        outcome = truth["bear_placement"].get(name)
        if not outcome or outcome["lifted_by"] != arm or outcome["released"]:
            return self.working_view(arm, "Selected arm has not lifted and held that bear")
        bear = truth["objects"][name]
        pose = self.state["robot"][f"{arm}_ee_pose"]
        if math.dist(bear["position_m"], truth["jaw_centers_m"][arm]) > 0.09:
            return self.working_view(arm, "Bear has slipped away from the jaws")

        basket = truth["objects"][truth["left_basket"]]
        lo, hi = basket["bbox_world_m"]
        rim = hi[2]
        if not self.lean_forward(arm, pose, bear["position_m"]):
            return self.working_view(arm, "Forward wrist tilt did not settle")

        truth = self.visible_state()["simulator_truth"]
        bear = truth["objects"][name]
        pose = self.state["robot"][f"{arm}_ee_pose"]
        x, y = [(lo[i] + hi[i]) / 2 - (bear["position_m"][i] - pose[i]) for i in range(2)]
        bottom = bear["bbox_world_m"][0][2]
        carry_z = pose[2] + max(0, rim + 0.022 - bottom)
        for phase, waypoint in (("raise", [*pose[:2], carry_z, *pose[3:]]),
                                ("carry", [x, y, carry_z, *pose[3:]])):
            if not self.reach(arm, waypoint, 0, 22):
                return self.working_view(arm, f"{phase} pose did not settle")

        truth = self.visible_state()["simulator_truth"]
        bear = truth["objects"][name]
        if math.dist(bear["position_m"], truth["jaw_centers_m"][arm]) > 0.09:
            return self.working_view(arm, "Bear slipped during transport")
        drop_z = carry_z + min(0, rim + 0.004 - bear["bbox_world_m"][0][2])
        drop = [x, y, drop_z, *pose[3:]]
        if not self.reach(arm, drop, 0, 14):
            return self.working_view(arm, "Basket lowering pose did not settle")
        self.move(arm, drop, 1, 18)
        self.move(arm, [x, y, carry_z, *pose[3:]], 1, 16)
        return self.working_view(arm, "Placement sequence completed")

    def dispatch(self, name, args):
        if name not in ("pick_world", "place_left"):
            return super().dispatch(name, args)
        fields = next(tool["parameters"]["required"] for tool in self.tools if tool["name"] == name)
        if not isinstance(args, dict) or args.keys() != set(fields) or args["arm"] not in ("left", "right"):
            raise ValueError("Invalid placement tool arguments")
        arm = args["arm"]
        if name == "pick_world":
            return self.pick_world(arm, *(number(args[key]) for key in ("x", "y", "jaw_z", "yaw_deg")))
        if not isinstance(args["object_name"], str):
            raise ValueError("Invalid object name")
        return self.place_left(arm, args["object_name"])


class VisionPlacementTools(RobotTools):
    tools = [*BASE_TOOLS,
             function("place_at_pixel", "Transport with the arm closed and release over an image-selected target opening or spot at the estimated world height.",
                      {"arm": ARM, "basket_u": NUMBER, "basket_v": NUMBER, "rim_z": NUMBER})]

    def dispatch(self, name, args):
        if name != "place_at_pixel":
            return super().dispatch(name, args)
        if not isinstance(args, dict) or args.keys() != {"arm", "basket_u", "basket_v", "rim_z"}:
            raise ValueError("Invalid image-based placement arguments")
        arm = args["arm"]
        u, v, rim = (number(args[key]) for key in ("basket_u", "basket_v", "rim_z"))
        height, width, _ = self.state["camera"]["shape"]
        if arm not in ("left", "right") or not (0 <= u < width and 0 <= v < height):
            raise ValueError("Expected an arm and a pixel inside the head image")
        return self.place_at_pixel(arm, u, v, rim)

    def place_at_pixel(self, arm, u, v, rim):
        hold = self.hold_action()[f"{arm}_ee_joint_state"][0]
        x, y, _ = self.project_head(u, v, rim)
        pose = self.state["robot"][f"{arm}_ee_pose"]
        jaw = tool_center(pose)
        if not self.lean_forward(arm, pose, jaw):
            return self.working_view(arm, "Forward wrist tilt did not settle")

        pose = self.state["robot"][f"{arm}_ee_pose"]
        jaw = tool_center(pose)
        dx, dy = x - jaw[0], y - jaw[1]
        carry_z = pose[2] + max(0, rim + 0.065 - jaw[2])
        carry = [pose[0] + dx, pose[1] + dy, carry_z, *pose[3:]]
        for phase, waypoint in (("raise", [*pose[:2], carry_z, *pose[3:]]), ("carry", carry)):
            if not self.reach(arm, waypoint, hold, 22):
                return self.working_view(arm, f"{phase} pose did not settle")

        drop = [*carry[:2], carry_z - 0.03, *carry[3:]]
        if not self.reach(arm, drop, hold, 14):
            return self.working_view(arm, "Lowering pose did not settle")
        if not self.reach(arm, drop, 1, 18) or self.state["robot"][f"{arm}_ee_joint_state"][0] < 0.8:
            return self.working_view(arm, "Release failed")
        if not self.reach(arm, carry, 1, 16):
            return self.working_view(arm, "Retreat failed after release")
        return self.working_view(arm, "Placement motion completed. Check the images for the result.")


class GeneralTaskTools(VisionPlacementTools):
    """Full blind toolset for all 11 RoboDojo tasks, including bimanual move_both and return_home."""

    MOVE_BOTH_FIELDS = {
        "lx", "ly", "lz", "lqw", "lqx", "lqy", "lqz", "left_opening",
        "rx", "ry", "rz", "rqw", "rqx", "rqy", "rqz", "right_opening",
        "steps", "view",
    }
    tools = [
        *VisionPlacementTools.tools,
        function("move_both", "Send simultaneous absolute flange targets to both left and right arms.", {
            "lx": NUMBER, "ly": NUMBER, "lz": NUMBER,
            "lqw": NUMBER, "lqx": NUMBER, "lqy": NUMBER, "lqz": NUMBER,
            "left_opening": NUMBER,
            "rx": NUMBER, "ry": NUMBER, "rz": NUMBER,
            "rqw": NUMBER, "rqx": NUMBER, "rqy": NUMBER, "rqz": NUMBER,
            "right_opening": NUMBER,
            "steps": STEPS_SCHEMA, "view": VIEW,
        }),
        function("return_home", "Open both grippers and return both arms to their initial joint positions.",
                 {"view": VIEW}),
    ]
    first_tool = None

    def __init__(self, run_dir, socket, state, deadline):
        super().__init__(run_dir, socket, state, deadline)
        self.home_poses = {arm: state["initial_robot"][f"{arm}_ee_pose"] for arm in ("left", "right")}
        self.home = {f"{arm}_arm_joint_state": state["initial_robot"][f"{arm}_arm_joint_state"]
                     for arm in ("left", "right")}

    @staticmethod
    def settled(pose, target, pos_tol=0.014):
        alignment = abs(sum(a * b for a, b in zip(pose[3:], target[3:])))
        return math.dist(pose[:3], target[:3]) <= pos_tol and alignment >= 0.998

    def reach(self, arm, target, opening, steps, pos_tol=0.014):
        action = self.hold_action()
        arm_pose = f"{arm}_ee_pose"
        gripper = f"{arm}_ee_joint_state"
        action.update({arm_pose: target, gripper: [opening]})
        settled_steps = 0
        for step in range(steps):
            if not self.step(action) or self.stopped():
                return False
            settled_steps = settled_steps + 1 if self.settled(self.state["robot"][arm_pose], target, pos_tol) else 0
            if step >= 5 and settled_steps >= 2:
                return True
        return self.settled(self.state["robot"][arm_pose], target, pos_tol)

    def dispatch(self, name, args):
        if name == "move_both":
            if not isinstance(args, dict) or args.keys() != self.MOVE_BOTH_FIELDS:
                raise ValueError("Invalid move_both arguments")
            steps = args["steps"]
            view = args["view"]
            lo = number(args["left_opening"])
            ro = number(args["right_opening"])
            if view not in VIEWS or type(steps) is not int or not 1 <= steps <= 18 or not (0 <= lo <= 1 and 0 <= ro <= 1):
                raise ValueError("Invalid steps, view, or gripper opening")
            lpose = normalize_pose(*(args[k] for k in ("lx", "ly", "lz", "lqw", "lqx", "lqy", "lqz")))
            rpose = normalize_pose(*(args[k] for k in ("rx", "ry", "rz", "rqw", "rqx", "rqy", "rqz")))
            self.move_both(lpose, lo, rpose, ro, steps)
            return [text(self.visible_state()), *images(self.run_dir, self.state, view)]
        if name == "return_home":
            if not isinstance(args, dict) or args.keys() != {"view"} or args["view"] not in VIEWS:
                raise ValueError("Invalid home camera view")
            for arm in ("left", "right"):
                pose = list(self.state["robot"][f"{arm}_ee_pose"])
                if pose[1] > -0.28:
                    for height, steps in ((1.055, 8), (1.100, 6)):
                        if pose[2] < height - 0.01:
                            pose[2] = height
                            opening = self.hold_action()[f"{arm}_ee_joint_state"][0]
                            if not self.reach(arm, pose, opening, steps, pos_tol=0.018):
                                return self.working_view(arm, "Home clearance failed")
                            pose = list(self.state["robot"][f"{arm}_ee_pose"])
            action = {**self.home, "left_ee_joint_state": [1], "right_ee_joint_state": [1]}
            home_ok = False
            for _ in range(24):
                if not self.step(action):
                    break
                robot = self.state["robot"]
                home_ok = all(
                    math.dist(robot[f"{arm}_ee_pose"][:3], target[:3]) <= 0.15
                    and abs(sum(a*b for a, b in zip(robot[f"{arm}_ee_pose"][3:], target[3:]))) >= math.cos(math.radians(10))
                    and robot[f"{arm}_ee_joint_state"][0] >= 0.8 for arm, target in self.home_poses.items()
                )
                if home_ok:
                    break
            return [text({"ok": home_ok, **self.visible_state()}), *images(self.run_dir, self.state, args["view"])]
        return super().dispatch(name, args)


def call_model(url, key, model, history, robot):
    payload = {"model": model, "input": history, "tools": robot.tools, "store": False,
               "stream": True, "reasoning": {"effort": "low"}, "parallel_tool_calls": False}
    if robot.passed:
        payload["tool_choice"] = "none"
    elif len(history) == 1 and robot.first_tool:
        payload["tool_choice"] = {"type": "function", "name": robot.first_tool}
    data = json.dumps(payload, allow_nan=False).encode()
    command = Request(url, data, {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    last_error = None
    for delay in (1, 3, 0):
        try:
            with urlopen(command, timeout=min(robot.remaining(), 180)) as response:
                if response.headers.get_content_type() == "application/json":
                    return json.load(response)
                for line in response:
                    robot.remaining()
                    if not line.startswith(b"data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == b"[DONE]":
                        break
                    event = json.loads(chunk)
                    if event.get("type") in ("response.completed", "response.incomplete"):
                        return event["response"]
                    if event.get("type") in ("response.failed", "error"):
                        break
                last_error = RuntimeError("Model stream ended before a response completed")
        except HTTPError as exc:
            last_error = RuntimeError(f"Model API returned HTTP {exc.code}")
            if exc.code != 429 and exc.code < 500:
                raise last_error from None
        except (URLError, TimeoutError, ConnectionError, HTTPException):
            robot.remaining()
            last_error = RuntimeError("Model API connection failed or timed out")
        if delay:
            time.sleep(min(delay, robot.remaining()))
    raise last_error


def without_images(parts):
    return [part if part["type"] != "input_image" else
            {"type": "input_image_digest", "sha256": sha256(part["image_url"].encode()).hexdigest()}
            for part in parts]


def build_prompt(args, state):
    if args.truth_placement:
        return PlacementTools, PLACEMENT_PROMPT.format(seconds=args.seconds)
    if args.blind_placement:
        return VisionPlacementTools, VISION_PLACEMENT_PROMPT.format(seconds=args.seconds)
    if args.pickup_only:
        return RobotTools, PICKUP_PROMPT.format(seconds=args.seconds)
    return GeneralTaskTools, build_direct_task_prompt(state, args.seconds, GeneralTaskTools.tools)


def run(args):
    run_dir = args.run_dir.resolve(strict=True)
    start = time.monotonic()
    state = request(args.socket, "observe", timeout=min(args.seconds, 30))
    toolset, prompt_text = build_prompt(args, state)
    robot = toolset(run_dir, args.socket, state, start + args.seconds)
    key = read_api_key(args.key_file)
    url = args.base_url.rstrip("/") + "/responses"
    initial = [text(prompt_text), text(robot.visible_state()), *images(run_dir, state, "all")]
    history = [{"role": "user", "content": initial}]
    result = {
        "task": state["task"],
        "seed": state["seed"],
        "layout": state["layout"],
        "model": args.model,
        "time_limit_s": args.seconds,
        "status": "completed",
    }

    def handle_sigterm(*_):
        raise KeyboardInterrupt("Received SIGTERM")

    signal.signal(signal.SIGTERM, handle_sigterm)

    with (run_dir / "policy-events.jsonl").open("w", buffering=1) as journal:
        def log(event, **fields):
            print(json.dumps({"event": event, "elapsed_s": round(time.monotonic() - start, 3), **fields},
                             ensure_ascii=False), file=journal)

        log("initial", visible=without_images(initial), tools=[tool["name"] for tool in robot.tools])
        try:
            while not robot.stopped() and not robot.passed:
                reply = call_model(url, key, args.model, history, robot)
                robot.remaining()
                output = reply.get("output", [])
                calls = [item for item in output if item["type"] == "function_call"]
                for item in output:
                    if item["type"] == "message":
                        message = "\n".join(part["text"] for part in item["content"] if part["type"] == "output_text")
                        log("message", text=message)
                        print(message)
                if not calls or robot.passed or robot.stopped():
                    break
                for entry in history:
                    if entry.get("type") == "function_call_output":
                        entry["output"] = [part for part in entry["output"] if part["type"] == "input_text"]
                for call in calls:
                    name, call_id = call["name"], call["call_id"]
                    arguments = call["arguments"]
                    log("tool_call", name=name, arguments=arguments)
                    try:
                        parts = robot.dispatch(name, json.loads(arguments))
                    except (ValueError, TypeError) as exc:
                        parts = [text({"error": f"Invalid robot tool arguments: {exc}"})]
                    except (OSError, RuntimeError) as exc:
                        robot.remaining()
                        parts = [text({"error": f"The simulator could not execute this request: {exc}"})]
                    log("tool_result", name=name, visible=without_images(parts))
                    history.extend([
                        {"type": "function_call", "name": name, "call_id": call_id, "arguments": arguments},
                        {"type": "function_call_output", "call_id": call_id, "output": parts},
                    ])
                    if robot.passed or robot.stopped():
                        break
        except TimeoutError:
            result["status"] = "timed_out"
        except KeyboardInterrupt:
            result["status"] = "interrupted"
        except RuntimeError as exc:
            result.update(status="error", error=str(exc))

    result.update(
        step=robot.state["step"],
        max_actions=robot.state.get("max_actions"),
        score=robot.state["score"],
        max_score=robot.state.get("max_score", robot.state["score"]),
        episode_success=robot.state["episode_success"],
        final_frame=robot.state["frame"],
        elapsed_s=round(time.monotonic() - start, 3),
    )
    if args.truth_placement:
        result["placement_passed"] = robot.passed
    (run_dir / "policy-result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return int(result["status"] == "error")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run-dir", "key-file", "socket"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--pickup-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--truth-placement", action="store_true")
    mode.add_argument("--blind-placement", action="store_true")
    mode.add_argument("--blind-classification", action="store_true", help="Alias for general multi-task blind mode")
    mode.add_argument("--general", action="store_true", help="General multi-task blind mode (default)")
    args = parser.parse_args()
    args.task = resolve_task(args.task)
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
