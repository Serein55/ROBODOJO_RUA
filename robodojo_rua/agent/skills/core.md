"""Core manipulation skill contract shared across all RoboDojo tasks (sim & real-robot compatible)."""

# Core Robot-Use Skill

## 1. Closed-Loop Perception-Action Cycle
Always follow this 4-stage loop; never chain blind open-loop assumptions:
1. **Perceive & Measure (Head + Perception Tools)**:
   - Call `rt.segment(queries)` on the head camera to get numbered masks, 3D world coordinates (`top_xyz`, `center_xyz`), physical dimensions (`size_xy_m`, `height_m`), narrow-axis `grasp_yaw_deg`, and an annotated overlay image (`overlay_path`).
   - Always inspect the returned overlay with `view_image` to confirm mask IDs and labels before acting.
   - If a specific item is missed by text queries, call `rt.segment_points([[u, v]])` or `rt.depth_3d([[u, v]])`.
2. **Pre-Grasp / Pre-Place Wrist Alignment (Eye-in-Hand Closed Loop)**:
   - Head-camera monocular estimates can still have 1-2 cm residual error.
   - Before precision grasping, stacking, inserting, or packing, use `rt.wrist_align(arm, query, ...)` (or `rt.pick_aligned(...)`) to hover ~6-8 cm above the target, inspect the live wrist camera, and recenter XY/yaw to millimeter precision before descending.
3. **Lift-First & Obstacle-Avoiding Motion**:
   - Whenever the scene contains a box, basket, rack, or tall obstacle, register its keep-out footprint from `rt.segment(...)` using `rt.register_obstacle_from_detection(det, name="...", margin=0.065, extra_z=0.07)` BEFORE moving any arm!
   - When grasping objects near a container/obstacle, ALWAYS lift the arm high first (`transit_z >= obstacle_top_z`), route around the obstacle horizontally, and descend **straight vertically** to grasp—never sweep diagonally at low height!
   - Use measured gripper opening (`grip_after`, `grasp_hint`) and `position_error_m`. If `approach`, `transit`, or `descend` fails to settle, STOP and retract **straight UP**—never push or probe sideways near movable containers.
4. **Objective Verification (`visual_diff` + `view_image`)**:
   - `ok: true` ONLY means the commanded arm motion settled. It NEVER proves grasp or task success.
   - After grasping, confirm via wrist/head image (or `rt.visual_diff`) that the object lifted with the fingers.
   - After releasing, verify support, alignment, and non-interference with previously placed objects.

## 2. Recovery & Budget Discipline
- Track every target explicitly in Python state: `located -> grasped -> placed -> verified`.
- Adjust **one variable at a time** (pixel/XY, `jaw_z`, `yaw_deg`, arm, or grasp feature).
- After **2 failed attempts** on the same target/parameters, switch strategy: change grasp part, rotate yaw, switch arm, stage on open table, or move to another clear target first.
- Check `remaining_steps` before every major sequence. Reserve `home_reserve_steps` (up to ~55 steps) when the task requires returning home.
- Stop immediately on `episode_end == True` or `remaining_steps == 0`.
