# Skill: `insert_tubes`

## 1. Dynamic Scene Schema
- **Target rack**: blue perforated test-tube rack (`measured_rack_top_z`, 10 large open holes `holes[i].xyz`, `occupied` flag).
- **Movable objects**: 3 lying white plastic test tubes with orange screw caps (`grasp_xy`, `jaw_z`, `top_dir_xy` pointing bottom->cap, `side`).
- **Keep-out obstacles**: register the rack only if a tube lies directly adjacent during pick; keep the rack unblocked during `insert_vertical`.

## 2. Layout-Adaptive Decision Tree
- Count tubes per side from `rt.detect_tubes_on_table()`. Pick `obs_arm` = the arm with **fewer** tubes (minimizes arm switching!).
- Call `rack = rt.calibrate_tube_rack(obs_arm=obs_arm)` ONCE (~12 steps) to measure millimeter-exact `rack_top_z` via gated two-view triangulation (`<= 6.5 px`) and keep `obs_arm` parked at its clear 45°-55° side vantage.
- Sort same-side tubes via `rt.rank_candidates(same_side_tubes, target_xy=rack_center[:2])` (easiest, unobstructed first).
- Assign each tube to a distinct free large hole on the **same side** of the rack, spacing adjacent inserted tubes by >= 1 hole when possible so seated shafts never occlude the next insertion.
- When switching to the other arm's remaining tube(s): pass `park_other_arm=True` into `rt.execute_tube_macro(...)` so the finished arm folds home **concurrently** in 14-DoF `fast_joint` while the working arm moves to hover over the next tube (saves ~25 steps!). Only re-position the finished arm as a side observer if `remaining_steps >= 165`.

## 3. Macro-Phase Script Blueprint
Execute **1 full tube per Python call** using the deterministic macro (never split pick, uprighting, carry, and insertion across separate LLM turns!):
```python
res = rt.execute_tube_macro(
    arm, tube, hole["xyz"], rack_top_z,
    observer_arm=obs_arm, park_other_arm=switching_arms,
    bottom_below_jaw_m=0.088, min_reserve_steps=38,
)
```
Inspect ONLY the returned `verify_image` (and `pbvs["overlay_path"]` if blocked) before starting the next tube.

## 4. Dedicated Perception & Motion Primitives
- `rt.detect_tubes_on_table(save_overlay="tubes_det.jpg")`: P1-2 zero-depth-drift tabletop ray backprojection (0 sim steps).
- `rt.calibrate_tube_rack(obs_arm, save_overlay="holes_cal.jpg")`: P1-2 + P2 gated two-view rack height calibration + all 10 hole 3D positions.
- `rt.detect_tube_rack_holes(rack_top_z=rack_top_z, save_overlay="holes_now.jpg")`: fast post-insertion check of free vs occupied holes.
- `rt.execute_tube_macro(...)` / `rt.pick_and_stand_upright(...)` / `rt.insert_vertical(..., auto_radial_side=True, use_pbvs=True, compliant_search=True)`.
- Safe retreat: `insert_vertical` uses P1-3 `release_and_retreat` (full open + 2-step hold + horizontal `-approach` pull-back clear of the orange cap before lifting).

## 5. Failure-Mode Checklist
- **NEVER guess `rack_top_z`**: a 1.5 cm height error causes ~3 cm Y projection drift behind the rack. Always use `calibrate_tube_rack`.
- **NEVER lift straight up right after opening on a side-grasped tube**: fingers snag the cap and tip the tube over (`insert_vertical` pulls back horizontally first).
- **Budget guard (500 steps total)**: with P0 `fast_joint` + 14-DoF concurrency (~95–110 steps/tube) and ~15-step concurrent `return_home()`, ALWAYS stop and run `rt.return_home()` with `>= 38` steps remaining so every seated tube scores cleanly.
