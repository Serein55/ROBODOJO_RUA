# Skill: `hang_mugs`

## 1. Dynamic Scene Schema
- **Rack**: central wooden pole base `(pole_x, pole_y)` on `TABLE_Z`, pole-branch junctions via `rt.vertical_line_z(u, v, pole_x, pole_y)`, and 3D `peg_base_xyz` -> `peg_tip_xyz` of lower/mid branches via gated two-view triangulation (`rt.triangulate`, `max_reproj_err_px <= 8 px`). Register the trunk and measured branches with `pt.upsert_rod(id, base_xyz, tip_xyz, radius_m)`.
- **Movable objects**: 3 mugs (`mug_xy`, `handle_xy`, `mug_radius`, `rim_z`, upright vs tipped).

## 2. Layout-Adaptive Decision Tree
- Pair **same-side mug + same-side arm + same-side lower branch** (NEVER cross midline while holding a mug).
- For each mug + branch candidate, call `plan = rt.plan_hook_hang(arm, mug_xy, handle_xy, mug_radius, peg_base_xyz, peg_tip_xyz, rim_z=rim_z)` offline (0 sim steps!).
- Call `rt.rank_candidates(...)` passing `delta_yaw_deg=plan["delta_yaw_deg"]` — **start with the upright, unobstructed same-side mug that needs the SMALLEST `|delta_yaw_deg|`** (never burn the first 200 steps on a 180° flip or tipped mug!).
- If a mug is lying horizontally, right it first with `rt.pick_and_stand_upright(...)`.
- If `|delta_yaw_deg| > 130°`, use `plan["mid_yaw_deg"]` two-step axial turn or `rt.table_regrasp(...)` before approaching the rack.

## 3. Macro-Phase Script Blueprint
1. **Turn 1 (Calibrate once, ~25 steps)**: `rt.segment(["mug", "mug rack"])` + 1 wrist snapshot (`position_observer_arm`) to triangulate lower-left & lower-right `peg_base_xyz`/`peg_tip_xyz`, then `rt.park(obs_arm)`.
2. **Per-mug Stage A (Pick + Pre-Slide)**: compute `plan = rt.plan_hook_hang(...)`, run `rt.pick_world(arm, plan["grasp_xy"][0], plan["grasp_xy"][1], jaw_z=plan["grasp_z"], yaw_deg=plan["pick_yaw_deg"])`, optionally register the mug envelope via `rt.attach_held_object(arm, kind="mug", mug_radius_m=mug_radius, world_dir_to_center_xy=plan["h_init"])`, then `rt.slide_and_release(arm, plan["start_xyz"], plan["end_xyz"], quat=plan["quat_wxyz"], pause_before_slide=True, observer_target_xyz=peg_tip_xyz)` (always pass `quat=plan["quat_wxyz"]` to preserve searched `branch_roll_deg`!). If the shared move cannot get the side view within the same ticks, use the available wrist or explicitly position the observer when there is budget.
3. **Stage B (Multi-View Alignment + Slide-Only Hold)**: Use head and observer images to click the same handle-opening center. Call `rt.visual_servo_align(arm, peg_tip_xyz, held_uv={"head": uv0, "right_wrist": uv1}, slide_axis_xyz=branch_axis)` (use the actual observer side). It corrects the error across the branch over short guarded moves. If correspondence or triangulation fails, inspect again before sliding. Shift the end waypoint by the verified TCP correction. Pass the selected `peg_id` and a stable mug `object_id`. Only a modeled `handle` capsule can touch that peg. Slide with `release_after_slide=False`; if `slide_and_release` flags `release_safe=False` (`gap_delta_mm > 2.5 mm`), do NOT release — back out and re-align.
4. **Stage C (Engagement Confirm + Parameterized Release)**: inspect the paused image to confirm the peg tip genuinely passes through the handle loop and can carry the mug's weight; ONLY after confirming engagement, call `rt.release_and_retreat(arm, retreat_vec=[0.0, 0.0, 0.075], settle_dz=-0.015, open_settle_steps=2)` and verify independent suspension via `view_image`/`visual_diff`. If a mug drops to the rack base and another untouched upright mug still exists, **switch to the easier upright mug first** before spending steps recovering the dropped one.

## 4. Dedicated Perception & Motion Primitives
- `rt.vertical_line_z(u, v, pole_x, pole_y)` + `rt.triangulate(..., max_reproj_px=8.0)`: exact 3D branch geometry (do NOT trust monocular depth on thin floating pegs!).
- `rt.plan_hook_hang(...)`: deterministic 90° handle-hole alignment (`h_target ⊥ b_xy`, away from working shoulder so opposite rim `-h_target` sits ~11 cm in front of the peg, completely clear of peg & pole!) + J6-safe 180° yaw selection.
- `rt.slide_and_release(..., pause_before_slide=True|False)`: auto-parks idle arm -> continuous S-curve carry -> stall-safe slide -> support settle -> P1-3 `release_and_retreat` (straight `+Z` up out of cup mouth for top-down rim pinches!).

## 5. Failure-Mode Checklist
- **90° Handle-Hole Rule**: NEVER point handle `h_dir` straight toward the peg (`h_dir // b_xy`); ALWAYS reuse `plan_hook_hang` (`h_target ⊥ b_xy`) on retries too.
- **NO low tabletop `side_quat` sweeps and NO slippery center-body pinch**: ALWAYS use `down_quat` opposite-rim pinch (`pick_rim` / `plan_hook_hang`) so ceramic mugs never slip during carry.
- **NEVER disable `verify_lift=False` on a mug grasp**: `pick_done` without lift verification does NOT prove the mug is held. Conversely, if `pick_world` returns `stopped` on a thin ceramic rim, inspect the wrist image first before re-picking — the mug may already be lifted cleanly!
- **NO single-view Z guessing**: NEVER adjust `Z` purely from head-camera `v_handle - v_peg` (forward `-Y` offset projects identically to lower `Z`); always verify 3D alignment across two views before sliding, and confirm peg-through-handle engagement before calling `release_and_retreat`.
- **Whole-chain budget gate (CRITICAL for tipped mugs!)**: before starting a new mug, budget the ENTIRE chain plus `home_reserve_steps`: an **upright mug** needs `>= 160 + home_reserve_steps`; a **tipped mug** (right + set down + regrasp + hang + verify) needs `>= 280 + home_reserve_steps`! Re-check budget after righting and before any regrasp — if remaining steps cannot cover hang + verify + `return_home`, stop retrying and call `rt.return_home()` immediately to lock in the score of already-hung mugs.
