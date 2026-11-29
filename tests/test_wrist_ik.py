"""Regression cases for the X5 loaded-wrist IK path; all angles in radians."""
import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation as R

from robodojo_rua.sim.wrist_ik import JAW_OFFSET, TURN_STEP, orientation, prepare, turn_step


class WristIKTests(TestCase):
    def setUp(self):
        self.pose = [0., 0., 1., 1., 0., 0., 0.]
        self.joints = np.zeros(6)
        self.limits = np.array([[-10., 10.]] * 5 + [[-3.14, 3.14]])

    def test_toothbrush_turn_around_fixed_jaw_uses_legal_long_arc(self):
        # Measured at step 273 in the original uq0WDB episode.
        pose = [-.44410619, -.13401932, 1.03696012, -.34839147, -.61537451, -.34816557, .61540079]
        joints = np.array([.429025, 1.864705, 1.701631, -1.408044, -.00001227, -2.171482])
        start = orientation(pose)
        goal = R.from_euler("z", 270, degrees=True) * R.from_quat([-.5, .5, .5, .5])
        jaw = pose[:3] + start.apply(JAW_OFFSET)
        target = [*(jaw - goal.apply(JAW_OFFSET)), *np.roll(goal.as_quat(), 1)]
        solve = Mock(side_effect=AssertionError("axial wrist turn must not run whole-arm IK"))
        for _ in range(25):
            result = turn_step(pose, target, joints, self.limits, solve)
            np.testing.assert_array_equal(result[:5], joints[:5])
            delta = result[-1] - joints[-1]
            self.assertTrue(0 < delta <= TURN_STEP + 1e-8)
            self.assertLessEqual(result[-1], self.limits[-1, 1])
            rot = orientation(pose) * R.from_rotvec([delta, 0, 0])
            pose = [*pose[:3], *np.roll(rot.as_quat(), 1)]
            np.testing.assert_allclose(pose[:3] + rot.apply(JAW_OFFSET), jaw, atol=1e-8)
            joints = result
            if (rot.inv() * goal).magnitude() < math.radians(.1):
                break
        self.assertLess((rot.inv() * goal).magnitude(), math.radians(.1))

    def test_axial_turn_with_translation_uses_general_ik_not_j6_shortcut(self):
        # Simultaneous 30-deg axial J6 twist AND 2 cm jaw translation must NOT drop translation!
        rot = R.from_rotvec([math.radians(30), 0., 0.])
        jaw_start = np.array(self.pose[:3]) + JAW_OFFSET
        jaw_goal = jaw_start + np.array([0., 0.02, 0.])
        goal = [*(jaw_goal - rot.apply(JAW_OFFSET)), *np.roll(rot.as_quat(), 1)]
        expected = np.array([0.05, 0.02, 0.0, 0.0, 0.0, math.radians(10)])
        solve = Mock(return_value={"status": "Success", "joint_value": expected.tolist()})
        result = turn_step(self.pose, goal, self.joints, self.limits, solve)
        solve.assert_called()
        np.testing.assert_allclose(result, expected)

    def test_non_axial_discards_branch_flip_and_unwraps_equivalent_solution(self):
        target = [*self.pose[:3], *np.roll(R.from_euler("y", 60, degrees=True).as_quat(), 1)]
        bad = {"status": "Success", "joint_value": [0, 0, 3.1, 0, 0, 0]}
        near = {"status": "Success", "joint_value": [math.tau+.03, 0, 0, 0, 0, 0]}
        solve = Mock(side_effect=[bad, near])
        result = turn_step(self.pose, target, self.joints, self.limits, solve)
        np.testing.assert_allclose(result, [.03, 0, 0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "No continuous"):
            turn_step(self.pose, target, self.joints, self.limits, Mock(return_value=bad))

    def test_both_grippers_preserved_and_no_second_ik_for_idle_arm(self):
        robots = [SimpleNamespace(type="target", arm_name=f"{arm}_arm", arm_joint_indices=list(range(6)))
                  for arm in ("left", "right")]
        data = SimpleNamespace(soft_joint_pos_limits=self.limits[None, ...])
        manager = SimpleNamespace(robot_list=robots, robot_key=[SimpleNamespace(data=data)]*2,
                                  solve_ik=Mock(side_effect=AssertionError("unexpected IK solve")))
        state = {}
        for arm in ("left", "right"):
            state[f"{arm}_ee_pose"] = self.pose
            state[f"{arm}_arm_joint_state"] = self.joints.tolist()
            state[f"{arm}_ee_joint_state"] = [.3]
        target = [*self.pose[:3], *np.roll(R.from_euler("x", 90, degrees=True).as_quat(), 1)]
        action = {"left_ee_pose": target, "right_ee_pose": [0, 0, 1, -1, 0, 0, 0],
                  "left_ee_joint_state": [0.], "right_ee_joint_state": [1.]}
        checked, _ = prepare(manager, state, {"left": 0., "right": 1.}, action, {})
        self.assertEqual(set(checked), {"left_arm_joint_state", "right_arm_joint_state",
                                        "left_ee_joint_state", "right_ee_joint_state"})
        np.testing.assert_allclose(checked["left_arm_joint_state"], [0, 0, 0, 0, 0, TURN_STEP])
        np.testing.assert_allclose(checked["right_arm_joint_state"], self.joints)
        for arm in ("left", "right"):
            self.assertEqual(checked[f"{arm}_ee_joint_state"], action[f"{arm}_ee_joint_state"])

    def test_close_lift_release_and_joint_actions_preserve_native_action(self):
        state = {f"{arm}_ee_pose": self.pose for arm in ("left", "right")}
        for arm in ("left", "right"):
            state[f"{arm}_ee_joint_state"] = [.3]
        action = {**state, "left_ee_joint_state": [0.], "right_ee_joint_state": [1.]}
        manager = Mock()
        commands = {"left": 0., "right": 1.}
        checked, history = prepare(manager, state, commands, action, {})
        self.assertIs(checked, action)
        for opening in (0., 1.):
            move = {**action, "left_ee_pose": [0., 0., 1.1, *self.pose[3:]], "left_ee_joint_state": [opening]}
            self.assertIs(prepare(manager, state, commands, move, history)[0], move)
        joints = {f"{arm}_arm_joint_state": [0.]*6 for arm in ("left", "right")}
        self.assertIs(prepare(manager, state, commands, joints, history)[0], joints)
        manager.solve_ik.assert_not_called()
