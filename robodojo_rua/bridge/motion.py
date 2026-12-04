"""Deterministic CPU planning and guarded execution from public robot state."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from robodojo_rua.agent.workspace_template.arx5_kinematics import (
    ARX5Kinematics, JOINT_LOWER, JOINT_UPPER, JAW_LOCAL,
    arm_pair_clearance as _arm_pair_clearance, quat_to_rot, segment_primitive_distance,
)

ARMS = ("left", "right")
MAX_TICKS = 240
# Discrete limits in radians per simulator action (one shared control tick).
JOINT_STEP = 0.23
JOINT_ACCEL = 0.15


class PlanError(ValueError):
    def __init__(self, reason, **details):
        self.stop = {"reason": reason, **details}
        super().__init__(f"{reason}: {details}")


@dataclass
class Segment:
    kind: str
    arms: tuple
    frames: list
    guards: dict
    stale: bool
    goal: dict
    reserve: int
    start: dict


@dataclass
class Plan:
    observation_id: int
    scene_version: int
    segments: list
    paths: dict
    digest: str


def _vector(values, size):
    a = np.asarray(values, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {size} finite numbers")
    return a


def _number_range(value, lo, hi, name):
    value = float(value)
    if not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return value


def _ticks(value, lo=1):
    return int(_number_range(value, lo, MAX_TICKS, "ticks"))


def _slerp(a, b, u):
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    theta = math.acos(min(dot, 1.0))
    if theta < 1e-5:
        return a
    return (math.sin((1.0 - u) * theta) * a + math.sin(u * theta) * b) / math.sin(theta)


def _quat(a):
    a = _vector(a, 4)
    norm = float(np.linalg.norm(a))
    if norm < 1e-8:
        raise ValueError("Zero quaternion")
    return a / norm


def _pose_errors(actual, target):
    a, b = _quat(actual[3:]), _quat(target[3:])
    return math.dist(actual[:3], target[:3]) * 1000, math.degrees(2 * math.acos(min(1, abs(float(a @ b)))))


def _minjerk(t):
    return t ** 3 * (10 + t * (-15 + 6 * t))


def _progress(t, cruise):
    if not cruise:
        return _minjerk(t)
    # Raised-cosine acceleration/deceleration with a bounded constant-speed middle.
    ramp = .20
    if t < ramp:
        return (t - ramp / math.pi * math.sin(math.pi * t / ramp)) / (2 * (1 - ramp))
    if t > 1 - ramp:
        return 1 - _progress(1 - t, True)
    return (t - ramp / 2) / (1 - ramp)


def _gap_mm(opening):
    # Public observation normalizes X5 joint7 with [-0.010, 0.044] m.
    # Both prismatic fingers move symmetrically; zero travel is the closed reference.
    return max(0.0, min(88.0, 2_000.0 * (0.054 * opening - 0.010)))


class MotionExecutor:
    def __init__(self, observe, act, publish):
        self.observe = observe
        self.act = act
        self.publish = publish
        self.scene_version = 0
        self.obstacles = []
        self._plans = OrderedDict()
        self._rejected = OrderedDict()
        self._kin = None
        self.attachments = {}
        self.attachment_version = 0

    def set_attachment(self, arm, capsules):
        if arm not in ARMS:
            raise ValueError("Invalid attachment arm")
        caps = self._parse_held_capsules({arm: capsules}).get(arm, [])
        if self.attachments.get(arm, []) != caps:
            if caps:
                self.attachments[arm] = caps
            else:
                self.attachments.pop(arm, None)
            self.attachment_version += 1
            self._plans.clear()

    def reconcile_open(self, obs):
        for arm in tuple(self.attachments):
            if obs.get("grip_commands", {}).get(arm, 0) >= .95 and self._measured_gap(obs, arm) >= 82.0:
                self.set_attachment(arm, [])


    def sync_scene(self, version, obstacles):
        if type(version) is not int or version < self.scene_version:
            raise ValueError("Scene version must increase")
        if not isinstance(obstacles, list) or len(obstacles) > 100:
            raise ValueError("Scene must contain at most 100 primitives")
        from robodojo_rua.bridge.scene import primitive
        checked = [primitive(obj) for obj in obstacles]
        if len({obj["id"] for obj in checked}) != len(checked):
            raise ValueError("Duplicate scene primitive IDs")
        if version == self.scene_version and checked != self.obstacles:
            raise ValueError("Conflicting scene version")
        if version > self.scene_version:
            self.obstacles = checked
            self.scene_version = version
            self._plans.clear()
        return {"scene_version": self.scene_version}

    def _kinematics(self, obs):
        if self._kin is None:
            self._kin = ARX5Kinematics(obs["initial_robot"], obs.get("camera", {}).get("table_surface_z", .765))
        return self._kin

    @staticmethod
    def _positions(obs):
        return {arm: _vector(obs["robot"][f"{arm}_arm_joint_state"], 6) for arm in ARMS}

    @staticmethod
    def _remaining(obs):
        return max(0, obs["max_actions"] - obs["step"])

    @staticmethod
    def _read_openings(obs):
        return {arm: float(obs.get("grip_commands", {}).get(arm, 1.0)) for arm in ARMS}

    def _solve(self, kin, arm, pose, seed, *, multi_start=True, max_jump_rad=None):
        p, r = _pose_errors(kin.fk_flange_pose(arm, seed), pose)
        if p < .3 and r < .2:
            return seed
        solved = kin.solve_ik(arm, pose[:3], pose[3:], q_init=seed, pos_tol=.0025,
                              ori_tol_deg=1.4, max_iters=45, multi_start=multi_start)
        if not solved["ok"]:
            raise PlanError("ik_unreachable", arm=arm)
        q = _vector(solved["q"], 6)
        if max_jump_rad is not None and float(np.max(np.abs(q - seed))) > max_jump_rad:
            raise PlanError("ik_unreachable", arm=arm)
        return q

    @staticmethod
    def _parse_held_capsules(raw):
        if not raw:
            return {}
        if not isinstance(raw, dict):
            raise ValueError("held_capsules must be an object mapping arm -> list of capsules")
        parsed = {}
        for arm, caps in raw.items():
            if arm not in ARMS:
                raise ValueError(f"Unknown arm in held_capsules: {arm!r}")
            if not isinstance(caps, (list, tuple)) or len(caps) > 8:
                raise ValueError(f"held_capsules[{arm!r}] must be a list of at most 8 capsules")
            arm_caps = []
            for idx, cap in enumerate(caps):
                if not isinstance(cap, dict):
                    raise ValueError("Each held capsule must be an object")
                name = str(cap.get("name") or f"obj{idx}")
                p0 = [float(x) for x in _vector(cap["p0_local"], 3)]
                p1 = [float(x) for x in _vector(cap["p1_local"], 3)]
                if any(abs(v) > 0.6 for v in (*p0, *p1)):
                    raise ValueError("held_capsules local coordinates must be within [-0.6, 0.6] m")
                rad = _number_range(cap["radius_m"], 0.002, 0.25, "held capsule radius_m")
                arm_caps.append({"name": name, "p0_local": p0, "p1_local": p1, "radius_m": rad})
            if arm_caps:
                parsed[arm] = arm_caps
        return parsed

    def _clearance(self, kin, qs, obstacles, handover, contacts=(), openings=None, held_capsules=None, contact_pairs=(), finger_geometry=False, support_ids=()):
        held_map = held_capsules or {}
        arms = {
            arm: kin.arm_capsules(
                arm, qs[arm], include_shoulder=True,
                handover_gap_mm=_gap_mm(openings[arm]) if handover or finger_geometry else None,
                held_capsules=held_map.get(arm),
            )
            for arm in ARMS
        }
        for arm, capsules in arms.items():
            for link, p0, p1, radius in capsules:
                # The tabletop is finite. The front base/pedestal area and
                # fingertip table contacts are handled separately.
                is_held = link.startswith("held.")
                if (
                    link != "shoulder"
                    and not link.startswith("gripper")
                    and (not is_held or ("tabletop" not in contacts and "tabletop" not in support_ids and f"{arm}.{link}/tabletop" not in contact_pairs))
                    and max(p0[1], p1[1]) > -.32
                ):
                    yield f"{arm}.{link}/tabletop", min(p0[2], p1[2]) - radius - kin.table_z
                for obj in obstacles:
                    if is_held and obj["id"] in support_ids:
                        continue
                    if (link.startswith("gripper") or is_held) and (obj["id"] in contacts or f"{arm}.{link}/{obj['id']}" in contact_pairs):
                        continue
                    d = segment_primitive_distance(p0, p1, obj)
                    yield f"{arm}.{link}/{obj['id']}", d - radius
            jaw, _ = kin.fk_jaw(arm, qs[arm])
            if jaw[1] > -.32:
                yield f"{arm}.jaw/tabletop", jaw[2] - kin.table_z + .002
        yield from _arm_pair_clearance(arms["left"], arms["right"], handover)

    def _checked(self, kin, start, frames, guards, step_index, *, start_opening):
        exclude = set(guards.get("exclude_ids", ()))
        obstacles = [obj for obj in self.obstacles if obj["id"] not in exclude]
        handover = guards.get("handover", False) is True
        contacts = guards.get("contact_ids", ())
        support_ids = tuple(guards.get("support_ids", ()))
        held_capsules = guards.get("_planned_attachments")
        if held_capsules is None:
            held_capsules = {**self._parse_held_capsules(guards.get("held_capsules")), **self.attachments}
        pairs = guards.get("contact_pairs", ())
        fingers = (guards.get("check_fingers") is True) or bool(support_ids)
        apertures = {arm: max([start_opening[arm], *(g[arm] for _, g in frames)]) for arm in ARMS}
        start_clearance = dict(self._clearance(kin, start, obstacles, handover, contacts, start_opening, held_capsules, pairs, fingers, support_ids))
        last = start
        velocity = {arm: np.zeros(6) for arm in ARMS}
        speed = _number_range(guards.get("max_joint_step_rad", JOINT_STEP), .02, JOINT_STEP, "joint step")
        tcp_limit = guards.get("max_tcp_step_mm")
        for index, (qs, _) in enumerate(frames, 1):
            for arm in ARMS:
                q = qs[arm]
                # Measured joints can lie a little outside conservative planning limits.
                lower, upper = np.minimum(start[arm], JOINT_LOWER), np.maximum(start[arm], JOINT_UPPER)
                if np.any(q < lower - 1e-4) or np.any(q > upper + 1e-4):
                    raise PlanError("joint_limit", arm=arm, at_step=step_index, at_tick=index)
                dq = q - last[arm]
                if np.max(np.abs(dq)) > speed + 1e-6 or np.max(np.abs(dq - velocity[arm])) > JOINT_ACCEL + 1e-6:
                    raise PlanError("joint_rate", arm=arm, at_step=step_index, at_tick=index)
                velocity[arm] = dq
                if tcp_limit is not None and np.any(dq):
                    travel = math.dist(kin.fk_jaw(arm, last[arm])[0], kin.fk_jaw(arm, q)[0]) * 1000.
                    if travel > tcp_limit + 1e-6:
                        raise PlanError("tcp_rate", arm=arm, at_step=step_index, at_tick=index,
                                        tcp_step_mm=round(travel, 2), max_tcp_step_mm=tcp_limit)
            # Check the commanded configuration and the midpoint between ticks.
            same_pose = all(np.array_equal(last[a], qs[a]) for a in ARMS)
            if same_pose and (index > 1 or not handover):
                last = qs
                continue
            for sample in ({arm: (last[arm] + qs[arm]) * .5 for arm in ARMS}, qs):
                for pair, clearance in self._clearance(kin, sample, obstacles, handover, contacts, apertures, held_capsules, pairs, fingers, support_ids):
                    # Permit an already touching configuration to retreat, but
                    # never deepen it or re-enter after obtaining clearance.
                    before = start_clearance.get(pair, 0.0)
                    if clearance < min(0.0, before) - .0005:
                        extra = {}
                        if held_capsules:
                            extra["active_held"] = {
                                a: [f"held.{str(c.get('name', i)).removeprefix('held.')}" for i, c in enumerate(cs)]
                                for a, cs in held_capsules.items() if cs
                            }
                        if pairs:
                            extra["contact_pairs"] = list(pairs)
                        raise PlanError("collision", pair=pair, clearance_mm=round(clearance * 1000, 1),
                                        at_step=step_index, at_tick=index, **extra)
                    if before < 0:
                        start_clearance[pair] = max(before, clearance)
            last = qs
        if any(np.max(np.abs(v)) > JOINT_ACCEL + 1e-6 for v in velocity.values()):
            raise PlanError("joint_rate", at_step=step_index, at_tick=len(frames))

    def _check_release_sweep(self, kin, qs, arm, start_open, held):
        """Check the opening fingers against registered geometry at the stationary release pose."""
        other = "right" if arm == "left" else "left"
        other_caps = kin.arm_capsules(other, qs[other], include_shoulder=True,
                                      handover_gap_mm=_gap_mm(start_open[other]), held_capsules=held.get(other))
        # Finger centerlines translate linearly by half the gap change.  Four
        # midpoint capsules, padded by the half-interval travel, cover the sweep.
        edges = np.linspace(_gap_mm(start_open[arm]), 88.0, 5)
        for lo, hi in zip(edges[:-1], edges[1:]):
            fingers = []
            for name, p, q, radius in kin.arm_capsules(arm, qs[arm], handover_gap_mm=(lo + hi) / 2):
                if name not in ("gripper_positive", "gripper_negative"):
                    continue
                radius += (hi - lo) / 4000
                fingers.append((name, p, q, radius))
                if max(p[1], q[1]) > -.32 and min(p[2], q[2]) - radius < kin.table_z:
                    raise PlanError("release_blocked", arm=arm, pair=f"{arm}.{name}/tabletop")
                for obj in self.obstacles:
                    if segment_primitive_distance(p, q, obj) <= radius:
                        raise PlanError("release_blocked", arm=arm, pair=f"{arm}.{name}/{obj['id']}")
            left, right = (fingers, other_caps) if arm == "left" else (other_caps, fingers)
            for pair, clearance in _arm_pair_clearance(left, right):
                if clearance < 0:
                    raise PlanError("release_blocked", arm=arm, pair=pair)

    def _segment(self, kin, obs, start, opening, spec, guards, index):
        if not isinstance(spec, dict):
            raise ValueError("Each step must be an object")
        if "kind" not in spec:
            raise ValueError(
                f"step[{index}] missing required 'kind' key "
                f"(allowed: 'move_ee', 'move_delta', 'trajectory', 'gripper', 'hold', 'home'; got keys={sorted(spec)})"
            )
        kind = spec["kind"]
        if kind not in {"move_ee", "move_delta", "trajectory", "gripper", "hold", "home"}:
            raise ValueError(f"Unknown motion step: {kind!r}")
        g = {**guards, **spec.get("guards", {})}
        arms = tuple(arm for arm in ARMS if arm in spec)
        target = dict(start)
        end_grip = dict(opening)
        desired = {}
        stale = bool(g.get("contact") or g.get("manipulate"))
        if kind == "trajectory":
            raw = spec.get("frames")
            if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_TICKS:
                raise ValueError("trajectory needs a nonempty list of frames")
            frames = []
            touched = set()
            for fi, frame in enumerate(raw):
                if not isinstance(frame, dict):
                    raise ValueError(f"trajectory frame[{fi}] must be an object mapping arm -> target")
                unknown_arms = set(frame) - set(ARMS)
                if unknown_arms:
                    raise ValueError(f"trajectory frame[{fi}] has unknown keys: {sorted(unknown_arms)} (expected 'left' and/or 'right')")
                if not frame:
                    raise ValueError(f"trajectory frame[{fi}] must specify 'left' and/or 'right'")
                target = dict(target)
                end_grip = dict(end_grip)
                for arm in ARMS:
                    if arm not in frame:
                        continue
                    touched.add(arm)
                    dest = frame[arm]
                    if not isinstance(dest, dict):
                        raise ValueError(f"trajectory frame[{fi}][{arm!r}] must be an object with 'q', 'pose', and/or 'opening'")
                    unknown_keys = set(dest) - {"q", "pose", "opening"}
                    if unknown_keys:
                        raise ValueError(f"trajectory frame[{fi}][{arm!r}] has unknown keys: {sorted(unknown_keys)} (allowed: 'q', 'pose', 'opening')")
                    if not any(k in dest for k in ("q", "pose", "opening")):
                        raise ValueError(f"trajectory frame[{fi}][{arm!r}] must include at least one of 'q', 'pose', 'opening'")
                    if "q" in dest:
                        target[arm] = _vector(dest["q"], 6)
                        desired[arm] = kin.fk_flange_pose(arm, target[arm])
                    elif "pose" in dest:
                        pose = _vector(dest["pose"], 7)
                        pose[3:] = _quat(pose[3:])
                        if max(_pose_errors(kin.fk_flange_pose(arm, target[arm]), pose)) > .15:
                            target[arm] = self._solve(kin, arm, pose, target[arm])
                        desired[arm] = [float(x) for x in pose]
                    if "opening" in dest:
                        end_grip[arm] = _number_range(dest["opening"], 0, 1, "opening")
                stale |= end_grip != (frames[-1][1] if frames else opening)
                frames.append((target, end_grip))
            arms = tuple(arm for arm in ARMS if arm in touched)
            if spec.get("retime"):
                frames = self._retime(kin, start, frames, g)
        else:
            if kind == "home" and not arms:
                arms = ARMS
            if kind in ("move_ee", "move_delta", "gripper") and not arms:
                raise ValueError(f"{kind} requires left and/or right")
            allowed_arm_keys = {
                "gripper": {"opening"},
                "move_ee": {"pose", "q", "opening"},
                "move_delta": {"delta_xyz", "quat", "opening"},
                "home": {"opening"},
            }.get(kind)
            for arm in arms:
                dest = spec.get(arm, {})
                if not isinstance(dest, dict):
                    raise ValueError(f"{kind}[{arm!r}] must be an object (e.g. {{'opening': 0.0}}), got {type(dest).__name__}")
                if allowed_arm_keys is not None:
                    unknown_keys = set(dest) - allowed_arm_keys
                    if unknown_keys:
                        raise ValueError(f"{kind}[{arm!r}] has unknown keys: {sorted(unknown_keys)} (allowed: {sorted(allowed_arm_keys)})")
                if kind == "gripper" and "opening" not in dest:
                    raise ValueError(f"gripper[{arm!r}] requires 'opening' in [0, 1]")
                if "opening" in dest:
                    end_grip[arm] = _number_range(dest["opening"], 0, 1, "opening")
                if kind == "home":
                    target[arm] = _vector(obs["initial_robot"][f"{arm}_arm_joint_state"], 6)
                    desired[arm] = obs["initial_robot"][f"{arm}_ee_pose"]
                    if spec.get("release"):
                        end_grip[arm] = 1.0
                if kind == "move_ee" and "q" in dest:
                    target[arm] = _vector(dest["q"], 6)
                    desired[arm] = kin.fk_flange_pose(arm, target[arm])
                elif kind in ("move_ee", "move_delta"):
                    pose = np.asarray(kin.fk_flange_pose(arm, start[arm]))
                    if kind == "move_delta":
                        pose[:3] += _vector(dest["delta_xyz"], 3)
                        if "quat" in dest:
                            pose[3:] = _quat(dest["quat"])
                    else:
                        pose = _vector(dest["pose"], 7)
                        pose[3:] = _quat(pose[3:])
                    target[arm] = self._solve(kin, arm, pose, start[arm], multi_start=True)
                    desired[arm] = [float(x) for x in pose]
            stale |= kind == "gripper" or end_grip != opening
            n = _ticks(spec.get("ticks", 6 if kind == "gripper" else 1))
            if kind in ("move_ee", "move_delta", "home"):
                suggested = self._joint_ticks(start, target, g.get("max_joint_step_rad", JOINT_STEP), g.get("cruise", False))
                n = max(n, suggested)
            if kind == "home" and spec.get("release") and any(self._measured_gap(obs, arm) < 84.5 for arm in arms):
                n = max(n, 6)
            g["_home_release"] = bool(spec.get("release"))
            if kind == "home" and all(
                _pose_errors(kin.fk_flange_pose(arm, start[arm]), desired[arm])[0] <= 15
                and _pose_errors(kin.fk_flange_pose(arm, start[arm]), desired[arm])[1] <= 2.5
                and float(np.max(np.abs(start[arm] - target[arm]))) <= 0.04
                and (not spec.get("release") or self._measured_gap(obs, arm) >= 84.5)
                for arm in arms
            ):
                n = 0
                target = dict(start)
            frames = None
            if kind in ("move_ee", "move_delta") and spec.get("space", "cartesian") == "cartesian" and any(
                "q" not in spec[arm] for arm in arms
            ):
                frames = self._cartesian(kin, start, target, desired, end_grip, n, g, index,
                                         pivot_at_jaw=spec.get("reference") == "jaw")
            if frames is None:
                frames = self._rate_limited_joint_frames(kin, start, target, end_grip, n, g)
        settle = _ticks(spec.get("settle_ticks", 4 if kind in ("move_ee", "move_delta", "home") else 0), lo=0)
        if frames:
            frames.extend([frames[-1]] * settle)
        start_open = dict(opening)
        initial_opening = self._read_openings(obs)
        for arm in ARMS:
            if initial_opening[arm] < .8 and opening[arm] <= initial_opening[arm]:
                gap = self._measured_gap(obs, arm)
            else:
                band = g.get("keep_gap_mm", {})
                gap = band.get(arm, [0, 0])[1] if isinstance(band, dict) else band[1]
            if gap > 0:
                start_open[arm] = max(start_open[arm], (gap / 2000. + .010) / .054)
        if spec.get("final_release"):
            if kind != "gripper" or len(arms) != 1 or end_grip[arms[0]] != 1.0:
                raise ValueError("final_release requires a stationary full opening of one arm")
            self._check_release_sweep(kin, start, arms[0], start_open, g.get("_planned_attachments", {}))
        try:
            if self._payload_rate_factor(kin, start, frames, g) > 1.00001:
                raise PlanError("payload_rate", at_step=index)
            self._checked(kin, start, frames, g, index, start_opening=start_open)
        except PlanError as exc:
            if kind != "home" or exc.stop["reason"] != "collision":
                raise
            lifted = dict(start)
            for arm in arms:
                pose = kin.fk_flange_pose(arm, start[arm])
                if pose[1] > -.28 and pose[2] < 1.055:
                    for z_lift in (1.055, 1.020):
                        if pose[2] >= z_lift - 0.005:
                            break
                        try:
                            lifted[arm] = self._solve(kin, arm, [*pose[:2], z_lift, *pose[3:]], start[arm], multi_start=True)
                            break
                        except PlanError:
                            continue
            speed = g.get("max_joint_step_rad", JOINT_STEP)
            i = self._joint_ticks(start, lifted, speed)
            j = self._joint_ticks(lifted, target, speed)
            frames = self._rate_limited_joint_frames(kin, start, lifted, end_grip, i, g)
            frames += self._rate_limited_joint_frames(kin, lifted, target, end_grip, j, g)
            frames.extend([frames[-1]] * settle)
            self._checked(kin, start, frames, g, index, start_opening=start_open)
        reserve = 0 if kind == "home" or not obs.get("home_reserve_steps") else self._return_estimate(kin, obs, target)
        return Segment(kind, arms, frames, g, stale, desired, reserve, start), target, end_grip

    @staticmethod
    def _joint_ticks(start, target, speed, cruise=False):
        speed = _number_range(speed, .02, JOINT_STEP, "joint step")
        peak = max(float(np.max(np.abs(target[arm] - start[arm]))) for arm in ARMS)
        vmax, amax = (1.25, 9.82) if cruise else (1.875, 5.78)
        return max(1, math.ceil(max(vmax * peak / speed, math.sqrt(amax * peak / JOINT_ACCEL))))

    @staticmethod
    def _joint_frames(start, target, opening, n, cruise=False):
        frames = []
        for i in range(1, n + 1):
            amount = _progress(i / n, cruise)
            frames.append(({arm: start[arm] + (target[arm] - start[arm]) * amount for arm in ARMS}, opening))
        return frames

    @staticmethod
    def _peak_tcp_step(kin, start, frames):
        peak = 0.
        previous = start
        for qs, _ in frames:
            for arm in ARMS:
                if np.any(qs[arm] != previous[arm]):
                    peak = max(peak, math.dist(kin.fk_jaw(arm, previous[arm])[0], kin.fk_jaw(arm, qs[arm])[0]) * 1000.)
            previous = qs
        return peak

    @staticmethod
    def _payload_rate_factor(kin, start, frames, guards):
        """Scale time for the fastest capsule end and the wrist's angular acceleration."""
        if "max_payload_step_mm" not in guards:
            return 1.
        factor = 1.
        for arm, caps in guards.get("_planned_attachments", {}).items():
            local = np.array([c[k] for c in caps for k in ("p0_local", "p1_local")]).T
            jaw, rot = kin.fk_jaw(arm, start[arm])
            ends = jaw[:, None] + rot @ local
            omega = np.zeros(3)
            speed = guards["max_payload_step_mm"]
            accel = guards["max_payload_angular_accel_rad"]
            for qs, _ in frames:
                jaw, new_rot = kin.fk_jaw(arm, qs[arm])
                next_ends = jaw[:, None] + new_rot @ local
                d = new_rot @ rot.T
                angle = math.acos(np.clip((np.trace(d) - 1) / 2, -1., 1.))
                vec = np.array([d[2,1]-d[1,2], d[0,2]-d[2,0], d[1,0]-d[0,1]])
                next_omega = vec * (angle / (2 * math.sin(angle)) if angle > 1e-6 else .5)
                factor = max(factor, float(np.linalg.norm(next_ends - ends, axis=0).max()) * 1000 / speed,
                             math.sqrt(np.linalg.norm(next_omega - omega) / accel))
                ends, rot, omega = next_ends, new_rot, next_omega
            factor = max(factor, math.sqrt(np.linalg.norm(omega) / accel))
        return factor

    def _rate_limited_joint_frames(self, kin, start, target, opening, n, guards):
        limit = guards.get("max_tcp_step_mm")
        if limit is None and "max_payload_step_mm" not in guards:
            return self._joint_frames(start, target, opening, n, guards.get("cruise", False))
        while n <= MAX_TICKS:
            frames = self._joint_frames(start, target, opening, n, guards.get("cruise", False))
            factor = self._payload_rate_factor(kin, start, frames, guards)
            if limit is not None:
                factor = max(factor, self._peak_tcp_step(kin, start, frames) / limit)
            if factor <= 1:
                return frames
            n = max(n + 1, math.ceil(n * factor * 1.05))
        raise PlanError("tcp_rate", max_tcp_step_mm=limit)

    def _cartesian(self, kin, start, target, desired, opening, n, guards, index, *, pivot_at_jaw):
        poses = {arm: np.asarray(kin.fk_flange_pose(arm, start[arm])) for arm in desired}
        def point(pose):
            p = np.asarray(pose, dtype=float)
            return p[:3] + quat_to_rot(p[3:]) @ JAW_LOCAL if pivot_at_jaw else p[:3]

        origins = {arm: point(pose) for arm, pose in poses.items()}
        goals = {arm: point(pose) for arm, pose in desired.items()}
        tcp_limit = guards.get("max_tcp_step_mm")
        distance_step = .013 if tcp_limit is None else min(.013, .85 * tcp_limit / 1000.)
        cruise = guards.get("cruise", False)
        peak_speed = 1.25 if cruise else 1.875
        n = max(n, *(math.ceil(math.dist(origins[a], goals[a]) * peak_speed / distance_step) for a in goals))
        max_step = _number_range(guards.get("max_joint_step_rad", JOINT_STEP), .02, JOINT_STEP, "joint step")
        while n <= MAX_TICKS:
            frames, previous = [], start
            velocity = {arm: np.zeros(6) for arm in ARMS}
            for i in range(1, n + 1):
                u = _progress(i / n, cruise)
                qs = dict(previous)
                for arm, pose in desired.items():
                    p = poses[arm]
                    xyz = (1 - u) * origins[arm] + u * goals[arm]
                    orientation = _slerp(_quat(p[3:]), _quat(pose[3:]), u)
                    if pivot_at_jaw:
                        xyz -= quat_to_rot(orientation) @ JAW_LOCAL
                    try:
                        qs[arm] = self._solve(kin, arm, [*xyz, *orientation], previous[arm], multi_start=False)
                    except PlanError:
                        qs[arm] = self._solve(kin, arm, [*xyz, *orientation], previous[arm],
                                              multi_start=True, max_jump_rad=max_step)
                dq = {arm: qs[arm] - previous[arm] for arm in ARMS}
                if any(np.max(np.abs(dq[a])) > max_step or np.max(np.abs(dq[a] - velocity[a])) > JOINT_ACCEL for a in ARMS):
                    break
                frames.append((qs, opening))
                previous, velocity = qs, dq
            if len(frames) == n:
                peak = self._peak_tcp_step(kin, start, frames) if tcp_limit is not None else 0.
                factor = self._payload_rate_factor(kin, start, frames, guards)
                if tcp_limit is not None:
                    factor = max(factor, peak / tcp_limit)
                if factor <= 1:
                    target.update(frames[-1][0])
                    return frames
                n = max(n + 2, math.ceil(n * factor * 1.05))
            else:
                n = max(n + 2, math.ceil(n * 1.5))
        raise PlanError("joint_rate", at_step=index)

    def _retime(self, kin, start, frames, guards):
        speed = _number_range(guards.get("max_joint_step_rad", JOINT_STEP), .02, JOINT_STEP, "joint step")
        velocity = {arm: np.zeros(6) for arm in ARMS}
        previous = start
        factor = 2
        for targets, _ in frames:
            for arm in ARMS:
                dq = targets[arm] - previous[arm]
                factor = max(factor, math.ceil(float(np.max(np.abs(dq))) / (speed * .75)),
                             math.ceil(float(np.max(np.abs(dq - velocity[arm]))) / (JOINT_ACCEL * .75)))
                velocity[arm] = dq
            previous = targets
        limit = guards.get("max_tcp_step_mm")
        if limit is not None:
            factor = max(factor, math.ceil(self._peak_tcp_step(kin, start, frames) / (limit * .80)))
        if len(frames) * factor > MAX_TICKS * 2:
            raise PlanError("joint_rate")
        out, previous = [], start
        for target, openings in frames:
            for i in range(1, factor + 1):
                u = i / factor
                out.append(({arm: previous[arm] + u * (target[arm] - previous[arm]) for arm in ARMS}, openings))
            previous = target
        return out

    def _return_estimate(self, kin, obs, next_q):
        home = {arm: _vector(obs["initial_robot"][f"{arm}_arm_joint_state"], 6) for arm in ARMS}
        poses = {arm: kin.fk_flange_pose(arm, next_q[arm]) for arm in ARMS}
        if all(_pose_errors(poses[arm], obs["initial_robot"][f"{arm}_ee_pose"])[0] <= 120 and
               _pose_errors(poses[arm], obs["initial_robot"][f"{arm}_ee_pose"])[1] <= 16 for arm in ARMS):
            return 4  # Allow room to release before finishing.
        clear = max((math.ceil(max(0.0, 1.06 - p[2]) / .008) for p in poses.values() if p[1] > -.28),
                    default=0)
        return self._joint_ticks(next_q, home, JOINT_STEP) + clear + 7

    @staticmethod
    def _validate_guards(guards):
        if not isinstance(guards, dict):
            raise ValueError("guards must be an object")
        if any(str(k).startswith("_") for k in guards):
            raise ValueError("Reserved motion guard")
        for k in ("deadline_step", "min_reserve_steps"):
            if k in guards and (type(guards[k]) is not int or guards[k] < 0):
                raise ValueError(f"{k} must be a nonnegative integer")
        for k in ("exclude_ids", "contact_ids", "contact_pairs", "support_ids"):
            if k in guards and (not isinstance(guards[k], (list, tuple)) or not all(isinstance(x, str) for x in guards[k])):
                raise ValueError(f"{k} must be a list of IDs")
        for k, maximum in (("max_track_err_mm", 500), ("max_joint_err_rad", 2), ("pos_tol_mm", 150),
                           ("rot_tol_deg", 180), ("safety_margin", 50), ("tracking_ticks", 10)):
            if k in guards:
                _number_range(guards[k], 1 if k == "tracking_ticks" else 0, maximum, k)
        if "held_capsules" in guards:
            MotionExecutor._parse_held_capsules(guards["held_capsules"])
        if "max_payload_step_mm" in guards or "max_payload_angular_accel_rad" in guards:
            if not all(type(guards.get(k)) in (int, float) for k in ("max_payload_step_mm", "max_payload_angular_accel_rad")):
                raise ValueError("Both numeric payload rate limits are required")
            _number_range(guards["max_payload_step_mm"], 1, 100, "payload step")
            _number_range(guards["max_payload_angular_accel_rad"], .001, .5, "payload angular acceleration")
        if "max_tcp_step_mm" in guards:
            cap = guards["max_tcp_step_mm"]
            if type(cap) not in (int, float):
                raise ValueError("max_tcp_step_mm must be numeric")
            _number_range(cap, 1, 100, "max_tcp_step_mm")
        for key in ("expect_gap_mm", "keep_gap_mm", "keep_opening"):
            if key not in guards:
                continue
            bands = guards[key]
            for band in bands.values() if isinstance(bands, dict) else [bands]:
                lo, hi = _vector(band, 2)
                if not 0 <= lo <= hi <= (1 if key == "keep_opening" else 100):
                    raise ValueError(f"Invalid {key} range")
            if isinstance(bands, dict) and set(bands) - set(ARMS):
                raise ValueError(f"Invalid {key} arm")

    def compile(self, obs, steps, guards, digest=None):
        if not isinstance(steps, list) or not 1 <= len(steps) <= 20:
            raise ValueError("Expected 1–20 motion steps")
        self._validate_guards(guards)
        id_ = int(obs["step"])
        key = json.dumps([id_, self.scene_version, self.attachment_version, steps, guards], sort_keys=True, allow_nan=False)
        if obs.get("episode_end") or self._remaining(obs) == 0:
            raise PlanError("episode_end")
        if digest is not None:
            cached = self._plans.get(digest)
            if cached is None or cached[0] != key:
                raise PlanError("stale_preview", observation_id=id_, scene_version=self.scene_version)
            return cached[1]
        if key in self._rejected:
            raise PlanError(**self._rejected[key])
        for cached_key, cached_plan in reversed(self._plans.values()):
            if cached_key == key:
                return cached_plan
        kin = self._kinematics(obs)
        qs, grip = self._positions(obs), self._read_openings(obs)
        def reject(stop):
            self._rejected[key] = dict(stop)
            if len(self._rejected) > 12:
                self._rejected.popitem(last=False)
            raise PlanError(**stop)

        segments, paths = [], {arm: [kin.fk_jaw(arm, qs[arm])[0].tolist()] for arm in ARMS}
        spent = 0
        planned = dict(self.attachments)
        for index, spec in enumerate(steps):
            if not isinstance(spec, dict):
                raise ValueError("Each step must be an object")
            self._validate_guards(spec.get("guards", {}))
            try:
                sg = spec.get("guards", {})
                hypothetical = self._parse_held_capsules(sg.get("held_capsules", guards.get("held_capsules")))
                segment, qs, grip = self._segment(kin, obs, qs, grip, spec,
                    {**guards, "_planned_attachments": {**hypothetical, **planned}}, index)
                if spec["kind"] == "gripper":
                    for arm in segment.arms:
                        if grip[arm] >= .95 and arm in planned:
                            planned.pop(arm)
                            segment.guards.setdefault("_release_thresholds", {})[arm] = 82.0
                        elif spec.get("release_gap_mm") is not None and arm in planned:
                            threshold = _number_range(spec["release_gap_mm"], 1, 88, "release_gap_mm")
                            if threshold <= self._measured_gap(obs, arm) + 1 or _gap_mm(grip[arm]) < threshold:
                                raise PlanError("release_aperture", arm=arm)
                            planned.pop(arm)
                            segment.guards.setdefault("_release_thresholds", {})[arm] = threshold
                    attach = self._parse_held_capsules(spec.get("attach_on_close"))
                    for arm, caps in attach.items():
                        if arm not in segment.arms or grip[arm] != 0 or arm not in sg.get("expect_gap_mm", {}):
                            raise ValueError("attach_on_close requires a guarded close on that arm")
                        planned[arm] = caps
                    segment.guards["_attach_on_close"] = attach
            except PlanError as exc:
                exc.stop.setdefault("at_step", index)
                reject(exc.stop)
            spent += len(segment.frames)
            reserved = 0 if segment.guards.get("allow_final") or segment.kind == "home" else (
                segment.reserve + int(segment.guards.get("safety_margin", 4)) if segment.reserve else 0
            )
            deadline = min(guards.get("deadline_step", obs["max_actions"]), sg.get("deadline_step", obs["max_actions"]))
            reserved = max(reserved, guards.get("min_reserve_steps", 0), sg.get("min_reserve_steps", 0))
            if id_ + spent > deadline or spent + reserved > self._remaining(obs):
                reject(dict(reason="budget", at_step=index, est_step_cost=spent, est_return_steps=segment.reserve,
                            remaining_steps=self._remaining(obs), deadline_step=deadline, safety_margin=reserved - segment.reserve if reserved else 0))
            for frame, _ in segment.frames:
                for arm in ARMS:
                    paths[arm].append(kin.fk_jaw(arm, frame[arm])[0].tolist())
            segments.append(segment)
        targets = [[{arm: q[arm].tolist() + [grip[arm]] for arm in ARMS} for q, grip in seg.frames] for seg in segments]
        digest = hashlib.sha256(json.dumps([key, targets], separators=(",", ":")).encode()).hexdigest()
        plan = Plan(id_, self.scene_version, segments, paths, digest)
        self._plans[digest] = (key, plan)
        while len(self._plans) > 12:
            self._plans.popitem(last=False)
        return plan

    @staticmethod
    def _selected_frames(obs, show, arms):
        aliases = {"top": "head", "left": "left_wrist", "right": "right_wrist"}
        wrist = obs.get("wrist_frames", {})
        views = {"head": obs["frame"], **{f"{arm}_wrist": path for arm, path in wrist.items()}}
        names = show.split() if isinstance(show, str) else show
        result = {}
        for name in names:
            if name == "active_wrist":
                result.update({f"{arm}_wrist": wrist[arm] for arm in arms if arm in wrist})
            else:
                name = aliases.get(name, name)
                if name in views:
                    result[name] = views[name]
        return result

    def reply(self, obs, spent, *, show="", arms=(), stopped=None, stale=False):
        state = self.publish(obs)
        terminal = obs.get("episode_end") or self._remaining(obs) == 0
        reserve = self._return_estimate(self._kinematics(obs), obs, self._positions(obs)) if obs.get("home_reserve_steps") else 0
        spare = self._remaining(obs) - reserve
        return {"ok": stopped is None, "motion_ok": stopped is None, "physical_state": "unknown",
                "next_allowed": "stop" if terminal else ("replan" if stopped else "observe_or_plan"), "spare_steps": spare,
                "remaining_after_home": spare, "observation": state, "observation_id": obs["step"], "step_cost": spent,
                "scene_version": self.scene_version, "scene_stale": stale or stopped is not None,
                "stopped": stopped, "images": self._selected_frames(state, show, arms)}

    @staticmethod
    def _action(qs, grip):
        return {key: value for arm in ARMS for key, value in (
            (f"{arm}_arm_joint_state", qs[arm].tolist()), (f"{arm}_ee_joint_state", [grip[arm]]),
        )}

    @staticmethod
    def _measured_gap(obs, arm):
        reading = obs.get("gripper_readings", {}).get(arm)
        return float(reading["gap_mm"]) if reading else _gap_mm(obs["robot"][f"{arm}_ee_joint_state"][0])

    @staticmethod
    def _gap_guard(obs, guards, key, arms):
        if key not in guards:
            return None
        bands = guards[key]
        bands = bands if isinstance(bands, dict) else {arm: bands for arm in arms}
        for arm, limits in bands.items():
            opening = obs["robot"][f"{arm}_ee_joint_state"][0]
            gap = MotionExecutor._measured_gap(obs, arm)
            if not limits[0] <= (opening if key == "keep_opening" else gap) <= limits[1]:
                return {"reason": "unexpected_gap" if key == "expect_gap_mm" else "grasp_lost",
                        "arm": arm, "gap_mm": round(gap, 2), "opening": opening, "expected": limits}
        return None

    def _commanded_aperture(self, obs, arm, command):
        return _gap_mm(command) / 88. if arm in obs.get("gripper_readings", {}) else command

    def _gripper_opening(self, obs, arm):
        if arm not in obs.get("gripper_readings", {}):
            return obs["robot"][f"{arm}_ee_joint_state"][0]
        return self._measured_gap(obs, arm) / 88.

    def _home_converged(self, obs, segment):
        actual_q = self._positions(obs)
        for arm in segment.arms:
            pos, rot = _pose_errors(obs["robot"][f"{arm}_ee_pose"], segment.goal[arm])
            goal_q = _vector(obs["initial_robot"][f"{arm}_arm_joint_state"], 6)
            if pos > 15 or rot > 2.5 or float(np.max(np.abs(actual_q[arm] - goal_q))) > 0.04:
                return False
            if segment.guards.get("_home_release") and self._measured_gap(obs, arm) < 84.5:
                return False
        return True

    def _endpoint(self, obs, segment):
        if segment.kind == "home":
            if segment.guards.get("_home_release"):
                for arm in segment.arms:
                    if self._measured_gap(obs, arm) < 84.5:
                        return {"reason": "gripper_unreached", "arm": arm, "gap_mm": self._measured_gap(obs, arm)}
            if not self._home_converged(obs, segment):
                return {"reason": "home_not_converged"}
        for arm, goal in segment.goal.items():
            if segment.kind == "home":
                continue
            pos, rot = _pose_errors(obs["robot"][f"{arm}_ee_pose"], goal)
            if pos > segment.guards.get("pos_tol_mm", 16) or rot > segment.guards.get("rot_tol_deg", 12):
                return {"reason": "unreached", "arm": arm, "pos_err_mm": round(pos, 2), "rot_err_deg": round(rot, 2)}
        if segment.kind == "gripper" and segment.frames:
            for arm in segment.arms:
                target = segment.frames[-1][1][arm]
                measured = self._gripper_opening(obs, arm)
                target = self._commanded_aperture(obs, arm, target)
                if (target >= .8 and measured < target - .12) or (target < .8 and measured >= .96):
                    return {"reason": "gripper_unreached", "arm": arm, "opening": measured}
        return self._gap_guard(obs, segment.guards, "expect_gap_mm", segment.arms)

    def _carry_gap_guards(self, obs, segment):
        guards = segment.guards
        if (obs.get("task") != "make_toast" or segment.kind not in ("move_ee", "move_delta")
                or not self.attachments or not segment.frames):
            return guards
        # A registered slice on a closed hand should still separate the fingertips.
        # Use existing ticks, including custom rt.run paths that omit carry guards.
        closed = [arm for arm in segment.arms if arm in self.attachments
                  and _gap_mm(segment.frames[-1][1][arm]) == 0
                  and _gap_mm(obs.get("grip_commands", {}).get(arm, 1.0)) == 0]
        bands = guards.get("keep_gap_mm", {})
        if not closed or not isinstance(bands, dict):
            return guards
        return {**guards, "keep_gap_mm": {**dict.fromkeys(closed, (1.0, 88.0)), **bands}}

    def run(self, obs, plan, show, show_on_stop, *, stop_after=None):
        segments = plan.segments if stop_after is None else plan.segments[:stop_after]
        spent, stale = 0, False
        bad, stable = {}, {}
        grip_status = {}
        kin = self._kinematics(obs)
        active = tuple(arm for arm in ARMS if any(arm in s.arms for s in segments))
        grasp_gaps = {}
        for index, segment in enumerate(segments):
            stale |= segment.stale
            bad.clear()
            stable.clear()
            stop = None
            tick = 0
            if index:
                actual = self._positions(obs)
                if any(np.max(np.abs(actual[a] - segment.start[a])) > .18 for a in ARMS):
                    stop = {"reason": "tracking_deviation", "at_step": index, "at_tick": 0}
                    return self.reply(obs, spent, show=show_on_stop, arms=segment.arms, stopped=stop, stale=True)
            gap_guards = self._carry_gap_guards(obs, segment)
            stop = (self._gap_guard(obs, gap_guards, "keep_gap_mm", segment.arms)
                    or self._gap_guard(obs, segment.guards, "keep_opening", segment.arms))
            if stop:
                stop.update(at_step=index, at_tick=0)
                return self.reply(obs, spent, show=show_on_stop, arms=segment.arms or active, stopped=stop, stale=stale)
            goals = {arm: self._commanded_aperture(obs, arm, segment.frames[-1][1][arm])
                     for arm in segment.arms} if segment.kind == "gripper" else {}
            for tick, (qs, grip) in enumerate(segment.frames, 1):
                previous = obs
                obs = self.act(self._action(qs, grip))
                spent += 1
                self.reconcile_open(obs)
                if segment.guards.get("track_grasp_band"):
                    for arm in segment.arms:
                        gap = self._measured_gap(obs, arm)
                        ref = grasp_gaps.get(arm)
                        if ref is not None and not max(.8, ref * .5) <= gap <= min(88., ref + max(7., ref * .5)):
                            stop = {"reason": "grasp_lost", "arm": arm, "gap_mm": gap, "initial_gap_mm": ref}
                            break
                    if stop:
                        break
                if obs.get("episode_end") or self._remaining(obs) == 0:
                    if index == len(segments) - 1 and segment.kind == "home" and self._home_converged(obs, segment):
                        break
                    stop = {"reason": "episode_end" if obs.get("episode_end") else "budget_exhausted"}
                    break
                stop = (self._gap_guard(obs, gap_guards, "keep_gap_mm", segment.arms)
                        or self._gap_guard(obs, segment.guards, "keep_opening", segment.arms))
                if stop:
                    break
                actual_q = self._positions(obs)
                for arm in segment.arms:
                    measured = obs["robot"][f"{arm}_ee_pose"]
                    tcp_limit = segment.guards.get("max_tcp_step_mm")
                    if tcp_limit is not None:
                        prev_pose = previous["robot"][f"{arm}_ee_pose"]
                        old_jaw = prev_pose[:3] + quat_to_rot(prev_pose[3:]) @ JAW_LOCAL
                        jaw = measured[:3] + quat_to_rot(measured[3:]) @ JAW_LOCAL
                        travel = math.dist(old_jaw, jaw) * 1000.
                        # Allow normal controller lag and command quantization.
                        if travel > 1.5 * tcp_limit + 3:
                            stop = {"reason": "tcp_overspeed", "arm": arm, "tcp_step_mm": round(travel, 2),
                                    "max_tcp_step_mm": tcp_limit}
                            break
                    if "max_payload_step_mm" in segment.guards:
                        caps = segment.guards["_planned_attachments"].get(arm, [])
                        if caps:
                            prev_pose = previous["robot"][f"{arm}_ee_pose"]
                            rot0, rot1 = quat_to_rot(prev_pose[3:]), quat_to_rot(measured[3:])
                            delta = np.subtract(measured[:3], prev_pose[:3])
                            travel = max(np.linalg.norm(delta + (rot1 - rot0) @ (JAW_LOCAL + c[k]))
                                         for c in caps for k in ("p0_local", "p1_local")) * 1000
                            if travel > 1.5 * segment.guards["max_payload_step_mm"] + 3:
                                stop = {"reason": "payload_overspeed", "arm": arm, "payload_step_mm": round(travel, 2)}
                                break
                    desired = kin.fk_flange_pose(arm, qs[arm])
                    pos, _ = _pose_errors(measured, desired)
                    qerr = float(np.max(np.abs(qs[arm] - actual_q[arm])))
                    track_mm = segment.guards.get("max_track_err_mm", 65)
                    stopped_mm = math.dist(previous["robot"][f"{arm}_ee_pose"][:3], measured[:3]) * 1000
                    stall = (segment.guards.get("abort_on_stall") and tick >= 3 and stopped_mm < 1.4
                             and pos > max(10, .56 * track_mm))
                    if pos > track_mm or qerr > segment.guards.get("max_joint_err_rad", .34) or stall:
                        bad[arm] = bad.get(arm, 0) + 1
                        if pos > track_mm or bad[arm] >= segment.guards.get("tracking_ticks", 3):
                            stop = {"reason": "tracking_deviation", "arm": arm, "pos_err_mm": round(pos, 2),
                                    "joint_err_rad": round(qerr, 4)}
                            break
                    else:
                        bad[arm] = 0
                    if segment.kind == "gripper":
                        g, prev = self._gripper_opening(obs, arm), self._gripper_opening(previous, arm)
                        stable[arm] = stable.get(arm, 0) + 1 if abs(g - prev) < .012 else 0
                if stop:
                    break
                if segment.kind == "home" and index == len(segments) - 1 and self._home_converged(obs, segment):
                    break
                release_ready = all(self._measured_gap(obs, a) >= threshold for a, threshold
                                    in segment.guards.get("_release_thresholds", {}).items())
                if segment.kind == "gripper" and release_ready and tick >= 2 and all(
                    (abs(self._gripper_opening(obs, arm) - target) < .04 or
                     (self._gripper_opening(obs, arm) > target and stable.get(arm, 0) >= 2))
                    for arm, target in goals.items()
                ):
                    break
            stop = stop or self._endpoint(obs, segment)
            for arm, threshold in segment.guards.get("_release_thresholds", {}).items():
                if self._measured_gap(obs, arm) >= threshold:
                    self.set_attachment(arm, [])
                elif not stop:
                    stop = {"reason": "gripper_unreached", "arm": arm, "required_gap_mm": threshold}
            attachments = segment.guards.get("_attach_on_close", {})
            # A paired close can miss on one side while the other is already holding.
            if not stop or (len(attachments) == 2 and stop["reason"] == "unexpected_gap"):
                for arm, caps in attachments.items():
                    gap = self._measured_gap(obs, arm)
                    low, high = segment.guards["expect_gap_mm"][arm]
                    if low <= gap <= high:
                        self.set_attachment(arm, caps)
                        grasp_gaps[arm] = gap
            if segment.kind == "gripper":
                for arm in segment.arms:
                    target = segment.frames[-1][1][arm]
                    gap = self._measured_gap(obs, arm)
                    grip_status[arm] = {"gap_mm": round(gap, 2),
                                        "status": "held_short" if target == 0 and gap >= 1.5 else "settled"}
            if stop:
                stop.update(at_step=index, at_tick=tick)
                return {**self.reply(obs, spent, show=show_on_stop, arms=segment.arms or active,
                                     stopped=stop, stale=stale), "gripper_status": grip_status}
        return {**self.reply(obs, spent, show=show, arms=active, stale=stale), "gripper_status": grip_status}

    def check_jog(self, obs, operation):
        arm, _, command = operation.partition("_")
        start = self._positions(obs)
        target = {a: q.copy() for a, q in start.items()}
        if command.startswith("j"):
            target[arm][int(command[1]) - 1] += math.radians(5 if command[2] == "p" else -5)
        opening = self._read_openings(obs)
        self._checked(self._kinematics(obs), start, [(target, opening)], {}, 0, start_opening=opening)

    def legacy(self, obs, action, guards, *, preserve_debug=False):
        self._validate_guards(guards)
        keys = set(action)
        joint_keys = {f"{arm}_arm_joint_state" for arm in ARMS}
        pose_keys = {f"{arm}_ee_pose" for arm in ARMS}
        grip_keys = {f"{arm}_ee_joint_state" for arm in ARMS}
        if keys not in (joint_keys | grip_keys, pose_keys | grip_keys):
            raise ValueError("Raw action needs both arms and grippers")
        kin = self._kinematics(obs)
        start = self._positions(obs)
        target, grip = dict(start), {}
        for arm in ARMS:
            grip[arm] = _number_range(_vector(action[f"{arm}_ee_joint_state"], 1)[0], 0, 1, "opening")
            if joint_keys <= keys:
                target[arm] = _vector(action[f"{arm}_arm_joint_state"], 6)
            else:
                pose = _vector(action[f"{arm}_ee_pose"], 7)
                pose[3:] = _quat(pose[3:])
                if max(_pose_errors(kin.fk_flange_pose(arm, start[arm]), pose)) > 1:
                    target[arm] = self._solve(kin, arm, pose, start[arm])
        # A one-tick input may be from the previous API, where an absolute
        # target was held by repeated calls. Cap it to a valid first tick.
        for arm in ARMS:
            dq = target[arm] - start[arm]
            peak = float(np.max(np.abs(dq)))
            if peak > JOINT_ACCEL:
                target[arm] = start[arm] + dq * JOINT_ACCEL / peak
        self._checked(kin, start, [(target, grip)], guards, 0, start_opening=self._read_openings(obs))
        if not preserve_debug and obs.get("home_reserve_steps") and not guards.get("allow_final"):
            reserve = self._return_estimate(kin, obs, target) + int(guards.get("safety_margin", 4))
            if self._remaining(obs) <= reserve:
                raise PlanError("budget", est_return_steps=reserve, remaining_steps=self._remaining(obs))
        if obs["step"] + 1 > guards.get("deadline_step", obs["max_actions"]) or self._remaining(obs) <= guards.get("min_reserve_steps", 0):
            raise PlanError("budget")
        result = self.act(self._action(target, grip))
        self.reconcile_open(result)
        return self.publish(result)
