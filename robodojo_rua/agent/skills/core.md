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
3. **Whole-Arm Kinematics, Obstacle Avoidance & Multi-Layout Fallbacks (0-Step Offline Checks)**:
   - Whenever the scene contains a box, basket, rack, or tall obstacle, register its keep-out footprint from `rt.segment(...)` using `rt.register_obstacle_from_detection(det, name="...", margin=0.065, extra_z=0.07)` BEFORE moving any arm! `_safe_transit_to_hover` automatically runs offline 5-capsule whole-arm (upper-arm/elbow/forearm/wrist/gripper) collision checks and selects high-elbow or corridor detours.
   - Before grasping an object—especially at far/awkward random layouts—call `rt.solve_best_grasp_ik(arm, target_jaw_xyz, symmetry="cylindrical"|"box"|"rim", base_yaw_deg=...)` (0 sim steps!). It automatically evaluates `0°..32°` forward tilt + yaw + 180° jaw flip, choosing the collision-free pose with maximum J6/J5 joint margin.
   - If `solve_best_grasp_ik` returns `suggest_pull_closer=True` (object beyond tilted reach, e.g. rear-center bowl), call `rt.pull_closer(arm, obj_xy, pull_dist=0.12)` to drag it into the comfortable workspace first, then re-segment and grasp!
   - If an object requires crossing a tall obstacle or turning `>120°`, use `rt.table_regrasp(...)` or `rt.bimanual_handoff(...)` instead of forcing an arm across an obstacle or into J6 limits.
4. **Grasp Dynamics, Early Slip Check & Safe Retreat**:
   - `rt.pick_world(...)` now closes progressively (2–3 stages to prevent flinging light objects) and performs a `+1.4 cm` micro-lift slip check (`verify_grasp_at_lift`) with fast in-place retry—failing fast at the table if empty instead of carrying air! Pass task-appropriate `grip_range=(lo, hi)` if needed.
   - During carry, the real-time slip watchdog monitors `gripper_q` every step (`dropped=True, reason="grasp_lost"`, or raises `rt.GraspLostException` when `raise_on_drop=True`).
   - When releasing in tight geometry (pegs, holes, slots, narrow boxes), use `rt.release_and_retreat(arm, retreat_vec=...)` (full open + 2-step stationary hold + task-safe retreat normal) so fingers never snag or yank placed objects.
5. **Objective Verification (`visual_diff` + `view_image`)**:
   - `ok: true` ONLY means the commanded arm motion settled. It NEVER proves grasp or task success.
   - After grasping, confirm via wrist/head image (or `rt.visual_diff`) that the object lifted with the fingers.
   - After releasing, verify support, alignment, and non-interference with previously placed objects.

## 2. Macro-Phase Execution, Candidate Ranking & Budget Discipline
- **Macro-Phase Paradigm (DO NOT micro-step across 15 LLM turns per object!)**: batch one coherent object/phase (`detect -> pick + 1.4 cm slip check -> carry -> PBVS/align -> safe release & retreat -> verify`) into ONE Python script call (`rt.execute_pick_place_macro` or the task-specific macro listed below), returning to inspect cropped ROI images ONLY at phase completion or exception (`GraspLostException` / blocked)!
- **Three-Speed Motion & 14-DoF Bimanual Concurrency**: empty transits, `park`, and `return_home` automatically use C2 quintic `fast_joint` streaming (~10–15 steps). When switching arms or parking an idle arm while approaching the next object, use `rt.bimanual_move_to(left_target=..., right_target=...)` (or `rt.execute_bimanual_streams`) to move BOTH arms simultaneously in the same control frames!
- **Deterministic Easy-First Ordering**: call `rt.rank_candidates(items, target_xy=...)` (0 sim steps!) to process reachable, same-side, unobstructed, low-rotation targets FIRST so points are locked in early.
- **Code vs Skill Redline**: rely on deterministic library functions (`solve_best_grasp_ik`, `triangulate_gated`, `measure_physical_size`, `relative_pbvs_align`, `rank_candidates`, and task-specific planners below) instead of hand-writing trigonometry or multi-stop loops!
- Track every target explicitly in Python state: `located -> grasped -> placed -> verified`.
- After **2 failed attempts** on the same target/parameters, switch strategy: change grasp part, rotate yaw, switch arm, `pull_closer` / `table_regrasp`, or move to another clear target first.
- Check `remaining_steps` before every major sequence. Reserve `home_reserve_steps` (up to ~55 steps) when the task requires returning home.
- Stop immediately on `episode_end == True` or `remaining_steps == 0`.
