# Skill: `insert_tubes`

## 1. Dynamic Scene Schema
- **Target rack**: blue perforated test-tube rack (`measured_rack_top_z`, 10 large open holes `holes[i].xyz`, `occupied` flag).
- **Movable objects**: 3 lying white plastic test tubes with orange screw caps (`grasp_xy`, `jaw_z`, `top_dir_xy` pointing bottom->cap, `side`).
- **Keep-out obstacles**: register visible rack geometry with a stable ID and pass `rack_id` for the intended tube/rack contact during insertion.

## 2. Layout-Adaptive Decision Tree
- Count tubes per side from `rt.detect_tubes_on_table()`. Pick `obs_arm` = the arm with **fewer** tubes (minimizes arm switching!).
- Call `rack = rt.calibrate_tube_rack(obs_arm=obs_arm)` ONCE (~12 steps) to measure millimeter-exact `rack_top_z` via gated two-view triangulation (`<= 6.5 px`) and keep `obs_arm` parked at its clear 45°-55° side vantage.
- Sort same-side tubes via `rt.rank_candidates(same_side_tubes, target_xy=rack_center[:2])` (lowest `rank_score` first; `priority_rank=1` is the first candidate).
- Assign each tube to a distinct free large hole on the **same side** of the rack, spacing adjacent inserted tubes by >= 1 hole when possible so seated shafts never occlude the next insertion.
- When switching to the other arm's remaining tube(s): pass `park_other_arm=True` into `rt.execute_tube_macro(...)` so the finished arm folds home **concurrently** in 14-DoF `fast_joint` while the working arm moves to hover over the next tube (saves ~25 steps!). Only re-position the finished arm as a side observer if `remaining_steps >= 165`.

## 3. Macro-Phase Script Blueprint
1. Before moving either arm, compare plausible tube/hole pairs with `execute_tube_macro(..., preview_only=True)`. Use the same observer, parking, rack and home reserve in execution. Read `checks` for the collision pair or budget refusal. `est_tube_steps` is the full route estimate when available.
2. Treat the budget per unfinished tube as a soft target. For the selected feasible preview `pv`, set the absolute deadline **before** any preparation. Use the same episode-stable `attempt_id` for staging, split primitives and retries across Python calls. The SDK saves its first deadline. Re-evaluate after release or an explicit decision to abandon the tube.
```python
s = rt.state()
reserve = max(42, s["home_reserve_steps"])
available = s["remaining_steps"] - reserve
share = available // unfinished_tubes
deadline = s["step"] + min(available, max(share, pv["est_tube_steps"]))
attempt_id = f"tube-{tube['id']}-first"  # ID from the initial tube list
with rt.motion_guards(attempt_id=attempt_id, deadline_step=deadline, min_reserve_steps=reserve):
    res = rt.execute_tube_macro(
        arm, tube, hole["xyz"], rack_top_z, rack_id=rack_id,
        observer_arm=obs_arm, park_other_arm=switching_arms,
        min_reserve_steps=reserve, deadline_step=deadline,
    )
```
In a later script, pass that same `attempt_id` to `insert_vertical`, `pick_and_stand_upright` or `execute_tube_macro`, or wrap low-level staging in `rt.motion_guards(attempt_id=attempt_id, min_reserve_steps=reserve)`. The original deadline still applies.
3. On `need_view` or `grasp_alarm`, stop the approach and inspect the existing head/wrist frames. A gap alarm may be a slip or a change of orientation while the tube is still held. Check `jaw_depth_reached` and `open_and_retreat_ok` for motion completion. Confirm that the tube stayed upright in its hole using the supplied post-release frame before counting it. `seated_ok` and `release_stable_ok` are unknown without object evidence.

## 4. Dedicated Perception & Motion Primitives
- `rt.detect_tubes_on_table(save_overlay="tubes_det.jpg")`: P1-2 zero-depth-drift tabletop ray backprojection (0 sim steps).
- `rt.calibrate_tube_rack(obs_arm, save_overlay="holes_cal.jpg")`: P1-2 + P2 gated two-view rack height calibration + all 10 hole 3D positions.
- `rt.detect_tube_rack_holes(rack_top_z=rack_top_z, save_overlay="holes_now.jpg")`: fast post-insertion check of free vs occupied holes.
- `rt.execute_tube_macro(...)` / `rt.pick_and_stand_upright(...)` / `rt.insert_vertical(..., auto_radial_side=True, use_pbvs=True, compliant_search=True)`.
- Use `rt.aim_idle_arm_camera(obs_arm, rack_xyz, work_step=approach_step)` when an open idle arm can move alongside a working-arm hover. If a shared-clock preview needs extra ticks, keep the working step and decide if a separate side view is worth the budget.
- Safe retreat: `insert_vertical` uses P1-3 `release_and_retreat` (full open + 2-step hold + horizontal `-approach` pull-back clear of the orange cap before lifting).

## 5. Failure-Mode Checklist
- **NEVER guess `rack_top_z`**: a 1.5 cm height error causes ~3 cm Y projection drift behind the rack. Always use `calibrate_tube_rack`.
- **NEVER lift straight up right after opening on a side-grasped tube**: fingers snag the cap and tip the tube over (`insert_vertical` pulls back horizontally first).
- **Budget guard (500 steps total)**: target `~16` calibration + `3 × 125` tubes + `~45` return-home (`~436/500`, leaving ~64 steps recovery margin). Check `step_breakdown` after each tube and ALWAYS run `rt.return_home()` with `>= 42` steps remaining so every seated tube scores cleanly.
