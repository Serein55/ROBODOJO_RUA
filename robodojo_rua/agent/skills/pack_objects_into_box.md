# Skill: `pack_objects_into_box`

## 1. Dynamic Scene Schema
- **Container**: open cardboard box measured via `box = rt.measure_container("cardboard box")` -> true interior floor cavity (`interior_center_xyz`, `safe_drop_bounds`, `floor_z`, `rim_z`) separated from outward-flaring flaps, with outer flaps auto-registered as a 3D keep-out obstacle (`_OBSTACLES["cardboard_box"]`).
- **Movable objects**: 4 items (`toy car`, `hammer`, `toothbrush`, `shoe`), each with `center_xyz`, `long_axis_yaw_deg`, `size_xy_m`, and **verified front vs back direction** (headlights, hammer head, bristle head, toe box — all must face **left `-X`** inside the box!).

## 2. Layout-Adaptive Decision Tree
- Determine `box_arm = "left" if box["interior_center_xyz"][0] <= 0.0 else "right"`. **EVERY insertion into the box MUST use `box_arm`** so the opposite forearm never sweeps across the tall box flaps!
- Use `rt.rank_candidates(items, target_xy=box["interior_center_xyz"][:2])` — pack easy same-side items first (zero handoff), then opposite-side items via `rt.table_regrasp(other_arm, obj_z, target_yaw_deg, new_arm=box_arm)` in the open front-center corridor (`y ≈ -0.18..-0.24`).
- Allocate 4 distinct Y-lanes evenly distributed inside `box["safe_drop_bounds"]` (`sy_min .. sy_max`), keeping `tx ≈ box["interior_center_xyz"][0]`, wider items (shoe, toy car) in outer lanes and slender items (hammer, toothbrush) in inner lanes.

## 3. Macro-Phase Script Blueprint
1. **Turn 1**: `box = rt.measure_container("cardboard box")` + `rt.segment(["toy car", "hammer", "toothbrush", "shoe"])` + `rt.collage(...)` zoomed crops of all 4 items to confirm exact front-vs-back orientation BEFORE any arm moves.
2. **Per item (1 macro call)**:
   - Compute exact `place_yaw_deg` rotating the item's verified **front** to `-X` (180° flip matters!).
   - If same-side: `rt.execute_pick_place_macro(box_arm, pick_xyz, [tx, lane_y, box["floor_z"]], pick_yaw_deg=grasp_yaw, place_yaw_deg=place_yaw, symmetry="box", container=box, min_reserve_steps=60)` (automatically runs offline 5-capsule whole-arm clearance check + 1.4 cm slip check + `place_in_container`!).
   - If opposite-side: `rt.table_regrasp(other_arm, pick_z, place_yaw, stage_xy=[0.0, -0.20], new_arm=box_arm)` -> `rt.place_in_container(box_arm, tx, lane_y, yaw_deg=place_yaw, container=box)`.
   - Inspect `visual_diff` / verify crop after each item to confirm lengthwise orientation, front facing `-X`, and undisturbed box pose.

## 4. Dedicated Perception & Motion Primitives
- `rt.measure_container("cardboard box")`: separates interior cavity from raised flaps and auto-registers the obstacle box.
- `rt.check_pose_collision(...)` / `rt.solve_best_grasp_ik(..., symmetry="box")`: 5-capsule whole-arm clearance check (prevents forearm/elbow sweeping box walls!).
- `rt.place_in_container(arm, tx, ty, yaw_deg=..., container=box, drop_clearance=0.042)`: clamps inside `safe_drop_bounds`, rotates high above flaps, descends with stall-retract protection, releases cleanly, and retracts straight up.
- `rt.table_regrasp(...)` / `rt.execute_pick_place_macro(...)`.

## 5. Failure-Mode Checklist
- **180° Front-vs-Back Mistake**: `long_axis_yaw_deg` is symmetric mod 180°—ALWAYS inspect zoomed crops so headlights / hammer head / bristles / shoe toe genuinely point `-X`!
- **Grasp long objects near their GEOMETRIC MIDPOINT**: grabbing a hammer near its head leaves a long tail that hits the box walls during descent.
- **NEVER reach across the box with the opposite arm**: whole-arm capsules will sweep/shift the box. Always hand off via front-center `table_regrasp`.
- **Budget guard (1300 steps)**: reserve `>= 60` steps for `rt.return_home()`.
