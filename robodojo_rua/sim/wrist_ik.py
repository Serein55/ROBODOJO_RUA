"""Continuous joint targets for in-hand turns of the ARX X5."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

JAW_OFFSET = np.array([0.1501, 0., 0.])
TURN_STEP = math.radians(12)
MAX_JOINT_STEP = math.radians(18)


def orientation(pose):
    return Rotation.from_quat([*pose[4:7], pose[3]])


def turn_step(pose, goal, current, limits, solve):
    start, end = orientation(pose), orientation(goal)
    relative = start.inv() * end
    rotation = relative.as_rotvec()
    angle = np.linalg.norm(rotation)
    offset = start.apply(JAW_OFFSET)
    jaw = pose[:3] + offset
    translation = goal[:3] + end.apply(JAW_OFFSET) - jaw

    # J6 rotates about link6 +X, which passes through the jaw center. For a
    # pure in-place axial turn (negligible jaw translation) the other five
    # joints can remain fixed; if translation is also requested, fall through
    # to the general continuous IK path so translation is never ignored.
    qx, _, _, qw = relative.as_quat()
    twist = 2 * math.atan2(qx, qw)
    axial = Rotation.from_rotvec([twist, 0., 0.])
    if (angle > math.radians(1) and np.linalg.norm(translation) < 0.003
            and (axial.inv() * relative).magnitude() < math.radians(1)):
        lo, hi = limits[-1]
        # Test the actual (non-wrapped) command against the finite wrist range.
        wrist = current[-1] + math.remainder(twist, math.tau)
        candidates = [q for q in (wrist, wrist-math.tau, wrist+math.tau) if lo <= q <= hi]
        if candidates:
            target = current.copy()
            distance = min(candidates, key=lambda q: abs(q-current[-1])) - current[-1]
            target[-1] += np.clip(distance, -TURN_STEP, TURN_STEP)
            return target

    # For a tilted turn, try successively closer jaw-centered waypoints. Only
    # a legal, locally continuous joint solution may reach native interpolation.
    if angle < math.radians(.3) and np.linalg.norm(translation) < .001:
        return current
    fraction = min(1., TURN_STEP / max(angle, 1e-12), .015 / max(np.linalg.norm(translation), 1e-12))
    for scale in (fraction, fraction / 2, fraction / 4):
        rot = start * Rotation.from_rotvec(scale * rotation)
        x, y, z, w = rot.as_quat()
        pose_step = [*(jaw + scale * translation - rot.apply(JAW_OFFSET)), w, x, y, z]
        solution = solve(pose_step)
        if solution["status"] != "Success":
            continue
        joints = np.asarray(solution["joint_value"], dtype=float)
        if joints.shape != current.shape or not np.isfinite(joints).all():
            continue
        nearest = joints + math.tau * np.rint((current - joints) / math.tau)
        if (np.all(nearest >= limits[:, 0]) and np.all(nearest <= limits[:, 1])
                and np.max(np.abs(nearest - current)) <= MAX_JOINT_STEP):
            return nearest
    raise ValueError("No continuous in-limit IK for this turn; choose another orientation or regrasp.")


def prepare(manager, state, commands, action, last_targets):
    """Preserve native actions except when a closed gripper is asked to turn."""
    targets = {}
    turning = set()
    for arm in ("left", "right"):
        key = f"{arm}_ee_pose"
        if key not in action:
            continue
        goal = action[key]
        desired = orientation(goal)
        previous, was_turning = last_targets.get(arm, (None, False))
        changed = previous is None or (orientation(previous).inv() * desired).magnitude() > math.radians(1)
        same_turn = was_turning and not changed and np.allclose(previous[:3], goal[:3], atol=1e-6, rtol=0)
        measured = state[f"{arm}_ee_joint_state"][0]
        opening = action[f"{arm}_ee_joint_state"][0]
        keeping_closed = commands.get(arm, 1.) < .95 and opening < .95 and opening <= max(.05, measured + .015)
        angle = (orientation(state[key]).inv() * desired).magnitude()
        if keeping_closed and (same_turn or (.008 < measured < .95 and changed and angle > math.radians(1))):
            turning.add(arm)
        targets[arm] = (goal, arm in turning)
    if not turning:
        return action, targets

    checked = {f"{s}_ee_joint_state": action[f"{s}_ee_joint_state"] for s in ("left", "right")}
    for idx, robot in enumerate(manager.robot_list):
        if robot.type != "target":
            continue
        arm = robot.arm_name.split("_")[0]
        key = f"{arm}_arm_joint_state"
        pose = state[f"{arm}_ee_pose"]
        current = np.asarray(state[key], dtype=float)

        def solve(target):
            return manager.solve_ik(target_pose=target, env_idx=0, robot=robot)

        if arm in turning:
            limits = manager.robot_key[idx].data.soft_joint_pos_limits[0][robot.arm_joint_indices].tolist()
            target = turn_step(pose, action[f"{arm}_ee_pose"], current, np.asarray(limits), solve)
        else:
            goal = action[f"{arm}_ee_pose"]
            if (math.dist(goal[:3], pose[:3]) < .0005 and
                    (orientation(pose).inv() * orientation(goal)).magnitude() < math.radians(.2)):
                target = current
            else:
                solution = solve(goal)
                target = solution["joint_value"] if solution["status"] == "Success" else current
        checked[key] = np.asarray(target).tolist()
    return checked, targets
