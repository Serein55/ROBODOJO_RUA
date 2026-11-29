"""Task-scoped simulator truth and geometric scoring for bear placement debugging."""

import json

import numpy as np
from transforms3d.quaternions import quat2mat


def values(vector):
    if hasattr(vector, "detach"):
        vector = vector.detach().cpu()
    return np.asarray(vector).round(6).tolist()


class PlacementTruth:
    def __init__(self, env, run_dir, *, live=True):
        self.run_dir = run_dir
        self.live = live
        self.pending = []
        self.layout = env.scene_manager.layout_manager
        self.records = {}
        for kind in ("Rigid", "Geometry"):
            for record in self.layout.get_layout_records(0, kind):
                name = record["inst_name"]
                bbox = self.layout.get_instance_bbox_vertices(name, 0)
                self.records[name] = (kind, record.get("label"), bbox)
        self.basket = self.layout.get_instance_name(0, "basket0")
        self.bears = [name for name, (_, label, _) in self.records.items() if label and label.startswith("cat2_")]
        if not self.bears or not self.basket or self.records[self.basket][2] is None:
            raise ValueError("Placement layout needs bear instances and a bounded left basket")
        self.initial_z = {}
        self.peak_lift = dict.fromkeys(self.bears, 0.0)
        self.lifted_by = {}
        self.settled_steps = dict.fromkeys(self.bears, 0)
        self.latest = None

    def object_state(self, name, kind, label, bbox):
        pos, quat = self.layout.get_instance_pose(0, inst_name=name)
        pos, quat = values(pos), values(quat)
        state = {"kind": kind, "label": label, "position_m": pos, "orientation_wxyz": quat}
        if bbox is not None:
            world = np.asarray(bbox).reshape(-1, 3) @ quat2mat(quat).T + pos
            state["bbox_world_m"] = [values(world.min(axis=0)), values(world.max(axis=0))]
        if kind == "Rigid":
            body = self.layout.get_scene_object(0, name)
            state["linear_velocity_mps"] = values(body.get_linear_velocity())
            state["angular_velocity_radps"] = values(body.get_angular_velocity())
        return state

    def capture(self, snapshot):
        objects = {name: self.object_state(name, *record) for name, record in self.records.items()}
        basket_min, basket_max = np.asarray(objects[self.basket]["bbox_world_m"])
        robot = snapshot["robot"]
        openings = {arm: robot[f"{arm}_ee_joint_state"][0] for arm in ("left", "right")}
        jaws = {}
        for arm in openings:
            pose = robot[f"{arm}_ee_pose"]
            jaws[arm] = np.asarray(pose[:3]) + 0.1501 * quat2mat(pose[3:])[:, 0]

        outcomes = {}
        for name in self.bears:
            bear = objects[name]
            pos = np.asarray(bear["position_m"])
            initial = self.initial_z.setdefault(name, pos[2])
            lift = float(pos[2] - initial)
            self.peak_lift[name] = max(self.peak_lift[name], lift)
            for arm, jaw in jaws.items():
                if lift >= 0.08 and openings[arm] < 0.8 and np.linalg.norm(pos - jaw) < 0.10:
                    self.lifted_by[name] = arm
            arm = self.lifted_by.get(name)
            lo, hi = np.asarray(bear["bbox_world_m"])
            inside = bool(np.all(lo[:2] >= basket_min[:2]) and np.all(hi[:2] <= basket_max[:2])
                          and lo[2] <= basket_max[2] - 0.015
                          and basket_min[2] <= pos[2] <= basket_max[2] + 0.01)
            released = arm is not None and openings[arm] >= 0.8
            stable = (np.linalg.norm(bear["linear_velocity_mps"]) <= 0.04
                      and np.linalg.norm(bear["angular_velocity_radps"]) <= 0.4)
            count = self.settled_steps[name] + 1 if inside and released and stable else 0
            self.settled_steps[name] = count
            outcomes[name] = {"peak_lift_m": round(self.peak_lift[name], 6), "lifted_by": arm,
                              "inside_left_basket": inside, "released": released,
                              "settled_steps": count, "passed": count >= 3}

        self.latest = {"step": snapshot["step"], "frame": snapshot["frame"],
                       "table_surface_z": snapshot["camera"]["table_surface_z"],
                       "classification_score": snapshot["score"],
                       "classification_success": snapshot["episode_success"],
                       "left_basket": self.basket, "bear_instances": self.bears,
                       "objects": objects, "jaw_centers_m": {arm: values(jaw) for arm, jaw in jaws.items()},
                       "robot": robot, "bear_placement": outcomes,
                       "passed": any(item["passed"] for item in outcomes.values())}
        if self.live:
            with (self.run_dir / "placement-truth.jsonl").open("a") as stream:
                print(json.dumps(self.latest, allow_nan=False), file=stream)
        else:
            self.pending.append(self.latest)

    def finish(self):
        if self.pending:
            with (self.run_dir / "placement-truth.jsonl").open("w") as stream:
                for row in self.pending:
                    print(json.dumps(row, allow_nan=False), file=stream)
