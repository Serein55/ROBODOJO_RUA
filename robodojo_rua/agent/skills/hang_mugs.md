# Skill: `hang_mugs`

## 1. Dynamic Scene Schema
- **Rack**: central wooden pole base `(pole_x, pole_y)` on `TABLE_Z`, pole-branch junctions via `rt.vertical_line_z(u, v, pole_x, pole_y)`, and 3D `peg_base_xyz` -> `peg_tip_xyz` of lower/mid branches via gated two-view triangulation (`rt.triangulate`, `max_reproj_err_px <= 8 px`). Register rack trunk as keep-out obstacle.
- **Movable objects**: 3 mugs (`mug_xy`, `handle_xy`, `mug_radius`, `rim_z`, upright vs tipped).

## 2. Layout-Adaptive Decision Tree
- Pair **same-side mug + same-side arm + same-side lower branch** (NEVER cross midline while holding a mug).
- For each mug + branch candidate, call `plan = rt.plan_hook_hang(arm, mug_xy, handle_xy, mug_radius, peg_base_xyz, peg_tip_xyz, rim_z=rim_z)` offline (0 sim steps!).
- Call `rt.rank_candidates(...)` passing `delta_yaw_deg=plan["delta_yaw_deg"]` — **start with the upright, unobstructed same-side mug that needs the SMALLEST `|delta_yaw_deg|`** (never burn the first 200 steps on a 180° flip or tipped mug!).
- If a mug is lying horizontally, right it first with `rt.pick_and_stand_upright(...)`.
- If `|delta_yaw_deg| > 130°`, use `plan["mid_yaw_deg"]` two-step axial turn or `rt.table_regrasp(...)` before approaching the rack.

## 3. Macro-Phase Script Blueprint
1. **Turn 1 (Calibrate once, ~25 steps)**: `rt.segment(["mug", "mug rack"])` + 1 wrist snapshot (`position_observer_arm`) to triangulate lower-left & lower-right `peg_base_xyz`/`peg_tip_xyz`, then `rt.park(obs_arm)`.
2. **Per-mug Stage A (Pick + Stage at Pre-Slide)**: compute `plan = rt.plan_hook_hang(...)`, run `rt.pick_world(arm, plan["grasp_xy"][0], plan["grasp_xy"][1], jaw_z=plan["grasp_z"], yaw_deg=plan["pick_yaw_deg"])`, then `rt.slide_and_release(arm, plan["start_xyz"], plan["end_xyz"], yaw_deg=plan["hang_yaw_deg"], pause_before_slide=True)` (auto-parks extended idle arm!).
3. **Pre-slide visual check + Slide**: mark `rt.pixel_of_cam(peg_tip_xyz)` on tight head + observer crop; if handle hole is BELOW peg tip (`v_handle > v_peg`), **RAISE `+dz` (`+0.015..+0.025 m`)** (NEVER lower!). Apply single `(dx, dy, dz)` shift to both `start_xyz` and `end_xyz`, then run `rt.slide_and_release(..., pause_before_slide=False)` and verify independent suspension via `view_image`/`visual_diff`.

## 4. Dedicated Perception & Motion Primitives
- `rt.vertical_line_z(u, v, pole_x, pole_y)` + `rt.triangulate(..., max_reproj_px=8.0)`: exact 3D branch geometry (do NOT trust monocular depth on thin floating pegs!).
- `rt.plan_hook_hang(...)`: deterministic 90° handle-hole alignment (`h_target ⊥ b_xy`, away from working shoulder so opposite rim `-h_target` sits ~11 cm in front of the peg, completely clear of peg & pole!) + J6-safe 180° yaw selection.
- `rt.slide_and_release(..., pause_before_slide=True|False)`: auto-parks idle arm -> continuous S-curve carry -> stall-safe slide -> support settle -> P1-3 `release_and_retreat` (straight `+Z` up out of cup mouth for top-down rim pinches!).

## 5. Failure-Mode Checklist
- **90° Handle-Hole Rule**: NEVER point handle `h_dir` straight toward the peg (`h_dir // b_xy`); ALWAYS reuse `plan_hook_hang` (`h_target ⊥ b_xy`) on retries too.
- **NO low tabletop `side_quat` sweeps**: default directly to `down_quat` opposite-rim pinch.
- **NEVER invert Z sign in oblique head view**: `v_handle > v_peg` means mug is TOO LOW -> raise `+Z`.
- **Budget guard (800 steps)**: max ~220 steps/mug; always reserve `>= 55` steps for `rt.return_home()`.
