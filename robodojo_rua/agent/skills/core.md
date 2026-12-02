# Core Manipulation Contract

> **Priority**: Follow the Task Skill below first when it specifies dedicated primitives or geometry rules.

## 1. Perceive, Verify Identity & Align (0-Step First)
- Call `rt.segment(queries)` or `rt.measure_physical_size(query)` (3-view posed DA3 depth + table calibration) and **always inspect `overlay_path` with `view_image`** to verify entity IDs and filter any clipped/stray boxes before acting.
- For exact 3D points (slots, holes, pegs, rims), call `rt.query_points([[u, v], ...])` (SOLVE 3-view epipolar triangulation with DA3 fallback, 0 sim steps).
- For sub-cm XY refinement before descending, call `rt.wrist_align(arm, query, hover_xyz, expected_xyz=..., tol_m=0.004)` (default `tol_m=0.008`; `expected_xyz` anchors target selection when multiple similar items appear in the wrist view) or `rt.project_cam(u, v, feature_z, cam)`.

## 2. 0-Step Kinematics, Collision & Budget Preflight
- **Naming invariant**: `quat_wxyz` / `quat` is ALWAYS a **4-float `[qw,qx,qy,qz]`** orientation quaternion; `q` is ALWAYS a **6-float joint angle vector**.
- Register tall obstacles/fixtures in `SceneModel` (`rt.register_obstacle_from_detection` / `rt.add_obstacle` / `pt.upsert_box` / `pt.upsert_rod`) before moving; offline checks and the gateway `MotionExecutor` share this single obstacle source.
- Use 0-step planners before committing steps:
  - `rt.plan_pick_place_transfer(pick_xyz, place_xyz, object_size_xyz=..., neighbors=...)`: checks full chain (`hover -> pick -> lift -> swept carry -> place -> retreat`) and compares direct tilted carry vs front-center staging with step estimates.
  - `rt.solve_best_grasp_ik(arm, jaw_xyz, symmetry=...)` (unlocks tilted cross-midline grasps) & `rt.move_jaw(..., preview_only=True)` / `rt.place_world(..., preview_only=True)` / `rt.move_arm_mode(..., preview_only=True)`.
  - `rt.preview_and_annotate(steps)` (`preview_step_cost=0`; inspect `est_step_cost`, `est_return_steps`, `spare_steps`, `stopped` and projected path overlay) before `rt.run(...)`:
    ```python
    q_ori = rt.orient_quat(yaw_deg=0.0)                      # 4-float [qw,qx,qy,qz]
    pose7 = [*rt.flange_for_jaw([x, y, z], q_ori), *q_ori]   # 7-float flange pose
    steps = [
        {"kind": "move_ee", "right": {"pose": pose7, "opening": 0.25}, "settle_ticks": 2},
        {"kind": "move_ee", "right": {"q": q6_joints, "opening": 0.25}, "settle_ticks": 2},
        {"kind": "gripper", "right": {"opening": 1.0}, "ticks": 6},
        {"kind": "home"},
    ]
    pv = rt.preview_and_annotate(steps)
    if pv["ok"]:
        res = rt.run(steps, plan_digest=pv["plan_digest"], observation_id=pv["observation_id"])
    ```

## 3. Execution, Verification & Budget Discipline
- Batch coherent phases (`pick -> carry -> place -> release_and_retreat`) via `rt.run` / `rt.place_world` / `rt.bimanual_move_to` instead of stop-and-go loops; pass `show=""` for free-space transits.
- Separate **motion `ok`**, **grasp hint (`gap_mm`)**, and **visual task completion**: verify trial-lift and post-release stability on the latest image (`view_image` / `rt.visual_diff`).
- CPU motion receipts expose `motion_ok`, `physical_state`, `next_allowed` and `remaining_after_home`. Reuse a successful preview digest. Registered held geometry survives Python restarts. Pass an episode-stable `object_id` to tube, slide or pick/place macros and the same ID to `rank_candidates` for cost-aware retries. For custom attempts call `rt.record_candidate_attempt(object_id, result, start_step=s0)`.
- Track target states explicitly (`located -> grasped -> placed -> verified`). After **2 failed attempts**, switch arm, grasp height/tilt, or staging strategy. Check `remaining_steps` and return-home budget before every major transfer; stop immediately on `episode_end == True`.
