"""Unit tests for P1-1 (URDF FK/IK, 5-capsule whole-arm collision, grasp-family IK) and P1-3 (grasp dynamics)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from unittest import TestCase

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = ROOT / "robodojo_rua" / "agent" / "workspace_template"
if str(TEMPLATE_DIR) not in sys.path:
    sys.path.insert(0, str(TEMPLATE_DIR))

from arx5_kinematics import ARX5Kinematics, segment_box_distance


DEFAULT_INITIAL_STATE = {
    "task": "hang_mugs",
    "instruction": ["Hang all the mugs on the mug rack."],
    "step": 0,
    "max_actions": 800,
    "home_reserve_steps": 24,
    "episode_end": False,
    "frame": "/frames/cam_head_0000.png",
    "wrist_frames": {
        "left": "/frames/video_cam_left_wrist_0000.jpg",
        "right": "/frames/video_cam_right_wrist_0000.jpg",
    },
    "camera": {
        "intrinsic_matrix": [[288.13, 0.0, 320.0], [0.0, 288.13, 240.0], [0.0, 0.0, 1.0]],
        "extrinsic_matrix": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.8660254, -0.5, -0.41],
            [0.0, 0.5, 0.8660254, 1.308],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "shape": [480, 640, 3],
        "table_surface_z": 0.765,
    },
    "initial_robot": {
        "left_arm_joint_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "right_arm_joint_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "left_ee_pose": [-0.299529, -0.3523, 0.9215, 0.707107, 0.0, 0.0, 0.707107],
        "right_ee_pose": [0.300471, -0.3523, 0.9215, 0.707107, 0.0, 0.0, 0.707107],
        "left_ee_joint_state": [1.0],
        "right_ee_joint_state": [1.0],
    },
    "robot": {
        "left_arm_joint_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "right_arm_joint_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "left_ee_pose": [-0.299529, -0.3523, 0.9215, 0.707107, 0.0, 0.0, 0.707107],
        "right_ee_pose": [0.300471, -0.3523, 0.9215, 0.707107, 0.0, 0.0, 0.707107],
        "left_ee_joint_state": [1.0],
        "right_ee_joint_state": [1.0],
    },
    "grip_commands": {"left": 1.0, "right": 1.0},
}


class P1KinematicsTests(TestCase):
    def setUp(self):
        self.kin = ARX5Kinematics(DEFAULT_INITIAL_STATE["initial_robot"], table_z=0.765)

    def test_fk_ik_roundtrip_both_arms(self):
        q_cases = [
            [0.0, 0.8, 1.1, -0.9, 0.0, 0.2],
            [-0.45, 1.35, 1.45, -1.15, -0.25, -0.8],
            [0.35, 1.15, 1.25, -0.85, 0.30, 1.2],
        ]
        for arm in ("left", "right"):
            for q in q_cases:
                pose = self.kin.fk_flange_pose(arm, q)
                ik = self.kin.solve_ik(arm, pose[:3], pose[3:])
                self.assertTrue(ik["ok"], f"IK failed for {arm} q={q}: {ik}")
                p_back, _ = self.kin.fk_flange(arm, ik["q"])
                self.assertLess(float(np.linalg.norm(p_back - np.array(pose[:3]))), 0.003)

    def test_capsule_collision_aabb_and_obb(self):
        # Solve a reachable pose for left arm, then place an obstacle directly intersecting its forearm capsule
        ik = self.kin.solve_ik_jaw("left", [-0.08, -0.10, 0.84], [0.5, -0.5, 0.5, 0.5])
        self.assertTrue(ik["ok"])
        caps = {name: (p0, p1, r) for name, p0, p1, r in self.kin.arm_capsules("left", ik["q"])}
        mid_forearm = 0.5 * (caps["forearm"][0] + caps["forearm"][1])
        aabb = {
            "name": "box_aabb",
            "x_min": float(mid_forearm[0] - 0.04),
            "y_min": float(mid_forearm[1] - 0.04),
            "x_max": float(mid_forearm[0] + 0.04),
            "y_max": float(mid_forearm[1] + 0.04),
            "z_min": 0.765,
            "top_z": float(mid_forearm[2] + 0.04),
        }
        col = self.kin.check_arm_collision("left", ik["q"], [aabb], ignore_links=("gripper",))
        self.assertTrue(col["colliding"])
        self.assertEqual(col["worst_obstacle"], "box_aabb")

        # OBB check: far box should have positive clearance
        far_obb = {"name": "far_box", "center_xyz": [0.35, 0.20, 0.85], "size_xyz": [0.10, 0.10, 0.12], "yaw_deg": 35.0}
        col_clear = self.kin.check_arm_collision("left", ik["q"], [far_obb], ignore_links=("gripper",))
        self.assertFalse(col_clear["colliding"])
        self.assertGreater(col_clear["min_clearance_m"], 0.05)

    def test_solve_best_grasp_ik_auto_tilts_far_rear_object(self):
        rear_bowl = [0.0, 0.08, 0.81]
        flat = self.kin.solve_best_grasp_ik("left", rear_bowl, symmetry="cylindrical", tilt_range_deg=(0.0,))
        tilted = self.kin.solve_best_grasp_ik("left", rear_bowl, symmetry="cylindrical", tilt_range_deg=(0.0, 12.0, 22.0, 32.0))
        self.assertFalse(flat["ok"])
        self.assertTrue(tilted["ok"])
        self.assertGreater(tilted["tilt_deg"], 0.0)

        too_far = self.kin.solve_best_grasp_ik("left", [0.0, 0.32, 0.80], symmetry="cylindrical")
        self.assertFalse(too_far["ok"])
        self.assertTrue(too_far["suggest_pull_closer"])


class P1GraspDynamicsTests(TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        t = Path(self._tmp.name)
        shutil.copy(TEMPLATE_DIR / "robot_tools.py", t / "robot_tools.py")
        shutil.copy(TEMPLATE_DIR / "arx5_kinematics.py", t / "arx5_kinematics.py")
        (t / "initial-state.json").write_text(json.dumps(DEFAULT_INITIAL_STATE))
        (t / ".robot_env.json").write_text(json.dumps({"robotctl": "/bin/true", "socket": "/tmp/none"}))
        # Import isolated copy of robot_tools
        self._saved_modules = {k: sys.modules.pop(k) for k in ("robot_tools", "arx5_kinematics") if k in sys.modules}
        sys.path.insert(0, str(t))
        import robot_tools as rt  # type: ignore

        self.rt = rt
        self.rt._LAST_STATE = json.loads(json.dumps(DEFAULT_INITIAL_STATE))
        self.rt._LAST_STATE["remaining_steps"] = 800
        # Stub out image verify save since dummy /frames don't exist
        self.rt._save_verify_jpg = lambda st, arm=None, out="verify_latest.jpg": out

    def tearDown(self):
        sys.path.pop(0)
        for k in ("robot_tools", "arx5_kinematics"):
            sys.modules.pop(k, None)
        sys.modules.update(self._saved_modules)
        self._tmp.cleanup()

    def _install_mock_sim(self, grip_fn):
        actions = []

        def fake_step(action):
            actions.append(json.loads(json.dumps(action)))
            st = json.loads(json.dumps(self.rt._LAST_STATE))
            st["step"] += 1
            st["remaining_steps"] = max(0, st["remaining_steps"] - 1)
            for arm in ("left", "right"):
                if f"{arm}_arm_joint_state" in action:
                    q_cmd = [float(v) for v in action[f"{arm}_arm_joint_state"]]
                    st["robot"][f"{arm}_arm_joint_state"] = q_cmd
                    if self.rt.KIN is not None:
                        st["robot"][f"{arm}_ee_pose"] = self.rt.KIN.fk_flange_pose(arm, q_cmd)
                if f"{arm}_ee_pose" in action:
                    st["robot"][f"{arm}_ee_pose"] = list(action[f"{arm}_ee_pose"])
                if f"{arm}_ee_joint_state" in action:
                    cmd = float(action[f"{arm}_ee_joint_state"][0])
                    st["grip_commands"][arm] = cmd
                    st["robot"][f"{arm}_ee_joint_state"] = [float(grip_fn(arm, cmd, st["step"], action))]
            self.rt._LAST_STATE = st
            return st

        self.rt.step_action = fake_step
        return actions

    def test_progressive_close_and_early_slip_abort(self):
        # Simulate empty grasp: closing always settles at 0.002 (< 0.014) -> must abort at +1.4cm without full lift!
        actions = self._install_mock_sim(lambda arm, cmd, step, act: 0.002 if cmd < 0.2 else cmd)
        res = self.rt.pick_world("left", -0.20, -0.15, jaw_z=0.795, yaw_deg=0.0, retry_on_slip=1)
        self.assertFalse(res["ok"])
        self.assertTrue(res["dropped"])
        self.assertEqual(res["failed_phase"], "verify_grasp_at_lift")
        self.assertEqual(res["reason"], "grasp_lost")
        # Verify progressive intermediate close command (0.45) was issued before 0.0
        left_grips = [a["left_ee_joint_state"][0] for a in actions if "left_ee_joint_state" in a]
        self.assertIn(0.45, left_grips)

    def test_stream_watchdog_raises_grasp_lost_exception(self):
        # Start holding an object (grip=0.35), then snap to 0.002 on step 4 -> must raise GraspLostException!
        self.rt._LAST_STATE["robot"]["left_ee_joint_state"] = [0.35]
        self.rt._LAST_STATE["grip_commands"]["left"] = 0.0
        self._install_mock_sim(lambda arm, cmd, step, act: 0.002 if (arm == "left" and step >= 4) else 0.35)
        with self.assertRaises(self.rt.GraspLostException):
            self.rt._stream_pose_path(
                "left",
                [-0.10, -0.10, 0.92],
                self.rt.down_quat(0.0),
                opening=0.0,
                check_drop=True,
                raise_on_drop=True,
            )

    def test_release_and_retreat_holds_open_2_steps_and_uses_retreat_vec(self):
        # Position left arm horizontally at [-0.15, -0.10, 0.90]
        q_side = self.rt.side_quat(0.0)
        start_jaw = [-0.15, -0.10, 0.90]
        self.rt._LAST_STATE["robot"]["left_ee_pose"] = [*self.rt.flange_for_jaw(start_jaw, q_side), *q_side]
        self.rt._LAST_STATE["robot"]["left_ee_joint_state"] = [0.30]
        self.rt._LAST_STATE["grip_commands"]["left"] = 0.0
        actions = self._install_mock_sim(lambda arm, cmd, step, act: cmd)

        res = self.rt.release_and_retreat("left", retreat_vec=[0.0, -0.06, -0.02], open_settle_steps=2)
        self.assertTrue(res["ok"])
        final_jaw = self.rt.jaw_center(self.rt._LAST_STATE["robot"]["left_ee_pose"])
        np.testing.assert_allclose(final_jaw, [-0.15, -0.16, 0.88], atol=0.005)
        # Ensure multiple open-gripper commands happened at start_jaw before moving away
        at_start_open = [
            a for a in actions
            if a["left_ee_joint_state"][0] >= 0.99
            and math.dist(self.rt.jaw_center(a["left_ee_pose"]), start_jaw) < 0.002
        ]
        self.assertGreaterEqual(len(at_start_open), 7)  # >=5 release + 2 open_settle_steps

    def test_p0_three_motion_modes_planning(self):
        tgt_jaw = [-0.18, -0.14, 0.88]
        tgt_q = self.rt.down_quat(0.0)
        tr_fast = self.rt.plan_pose_trajectory("left", tgt_jaw, tgt_q, motion_mode="fast_joint", opening=1.0)
        tr_carry = self.rt.plan_pose_trajectory("left", tgt_jaw, tgt_q, motion_mode="carry_smooth", opening=0.0)
        tr_prec = self.rt.plan_pose_trajectory("left", tgt_jaw, tgt_q, motion_mode="precision_cart", opening=0.0)

        self.assertTrue(all("q" in f for f in tr_fast))
        self.assertLessEqual(len(tr_fast), 16)
        self.assertTrue(all("pose" in f for f in tr_carry))
        self.assertTrue(all("pose" in f for f in tr_prec))
        self.assertGreater(len(tr_prec), len(tr_carry))

    def test_p0_bimanual_concurrent_14dof_joint_and_pose(self):
        actions = self._install_mock_sim(lambda arm, cmd, step, act: cmd)
        # Put right arm away from home so both arms must genuinely move simultaneously
        ik_r = self.rt.KIN.solve_ik_jaw("right", [0.16, -0.10, 0.88], self.rt.down_quat(0.0))
        self.assertTrue(ik_r["ok"])
        self.rt._LAST_STATE["robot"]["right_arm_joint_state"] = list(ik_r["q"])
        self.rt._LAST_STATE["robot"]["right_ee_pose"] = self.rt.KIN.fk_flange_pose("right", ik_r["q"])

        # 1) Joint-space 14-DoF concurrent move: left approaches hover WHILE right folds home
        res_j = self.rt.bimanual_move_to(
            left_target={"jaw": [-0.18, -0.14, 0.88], "quat": self.rt.down_quat(0.0), "opening": 1.0},
            right_target="home",
            left_mode="fast_joint",
            right_mode="fast_joint",
            settle_steps=2,
        )
        self.assertTrue(res_j["ok"])
        self.assertEqual(res_j["space"], "joint_14dof")
        self.assertLessEqual(res_j["steps_used"], 20)
        self.assertTrue(self.rt._at_home(self.rt._LAST_STATE["robot"], "right"))
        np.testing.assert_allclose(
            self.rt.jaw_center(self.rt._LAST_STATE["robot"]["left_ee_pose"]),
            [-0.18, -0.14, 0.88],
            atol=0.008,
        )

        # 2) Mixed pose + joint 14-DoF concurrent move: left carries smoothly (holding object -> grip=0.25) while right hovers
        actions = self._install_mock_sim(lambda arm, cmd, step, act: 0.25 if (arm == "left" and cmd < 0.2) else cmd)
        self.rt._LAST_STATE["robot"]["left_ee_joint_state"] = [0.25]
        res_p = self.rt.bimanual_move_to(
            left_target={"jaw": [-0.14, -0.12, 0.90], "quat": self.rt.down_quat(0.0), "opening": 0.0},
            right_target={"jaw": [0.18, -0.14, 0.88], "quat": self.rt.down_quat(0.0), "opening": 1.0},
            left_mode="carry_smooth",
            right_mode="fast_joint",
            settle_steps=1,
        )
        self.assertTrue(res_p["ok"])
        self.assertEqual(res_p["space"], "pose_14dof")
        self.assertTrue(all("left_ee_pose" in a and "right_ee_pose" in a for a in actions))

    def test_p0_return_home_concurrent_fast(self):
        actions = self._install_mock_sim(lambda arm, cmd, step, act: cmd)
        for arm, xyz in (("left", [-0.16, -0.10, 0.84]), ("right", [0.16, -0.10, 0.84])):
            ik = self.rt.KIN.solve_ik_jaw(arm, xyz, self.rt.down_quat(0.0))
            self.assertTrue(ik["ok"])
            self.rt._LAST_STATE["robot"][f"{arm}_arm_joint_state"] = list(ik["q"])
            self.rt._LAST_STATE["robot"][f"{arm}_ee_pose"] = self.rt.KIN.fk_flange_pose(arm, ik["q"])
            self.rt._LAST_STATE["robot"][f"{arm}_ee_joint_state"] = [0.2]

        res = self.rt.return_home()
        self.assertTrue(res["ok"])
        self.assertLessEqual(len(actions), 26)
        self.assertTrue(self.rt._at_home(self.rt._LAST_STATE["robot"], "left"))
        self.assertTrue(self.rt._at_home(self.rt._LAST_STATE["robot"], "right"))

    def test_p4_rank_candidates_easy_first(self):
        cands = [
            {"id": "far_unreachable", "xyz": [0.0, 0.34, 0.80]},
            {"id": "easy_left", "xyz": [-0.20, -0.16, 0.80], "yaw_deg": 5.0},
            {"id": "crowded_left", "xyz": [-0.19, -0.15, 0.80], "yaw_deg": 75.0},
        ]
        ranked = self.rt.rank_candidates(cands, target_xy=[-0.10, -0.10])
        self.assertEqual(ranked[0]["id"], "easy_left")
        self.assertEqual(ranked[-1]["id"], "far_unreachable")
        self.assertFalse(ranked[-1]["reachable"])

    def test_pick_and_stand_upright_propagates_grasped_hint(self):
        self._install_mock_sim(lambda arm, cmd, step, act: 0.24 if (arm == "right" and cmd < 0.2) else cmd)
        res = self.rt.pick_and_stand_upright(
            "right", 0.16, -0.14, 0.785, [0.0, 1.0], target_xy=[0.05, 0.05], min_grip=0.04
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["stood_upright"])
        self.assertTrue(res["grasped_hint"])


if __name__ == "__main__":
    import unittest

    unittest.main()
