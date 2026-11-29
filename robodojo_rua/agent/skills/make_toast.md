# Skill: `make_toast`

## 1. Dynamic Scene Schema
- **Articulated appliance**: toaster body OBB (register as keep-out obstacle during bread picks), two narrow top slots (`slot_1_xyz`, `slot_2_xyz`, `slot_yaw_deg`, `toaster_top_z` via gated two-view triangulation), and side push-down lever (`lever_top_xyz`, `lever_bottom_xyz`).
- **Movable objects**: 2 bread slices (`bread_xy`, `bread_yaw_deg`, `thickness_m`, `height_m`, `side`).

## 2. Layout-Adaptive Decision Tree
- Locate toaster, slots, lever, and both bread slices first; use `rt.position_observer_arm(obs_arm, toaster_top_xyz, mode="insert")` to triangulate exact `toaster_top_z` and slot centers (`gated_ok=True`, `max_reproj_err_px <= 8 px`).
- Rank the 2 bread slices via `rt.rank_candidates(...)` (same-side of toaster first).
- Use the same-side arm to insert into the toaster slots; if a bread slice starts on the opposite side of the toaster, transfer via `rt.table_regrasp(..., new_arm=toaster_arm)` in the open front-center zone so the forearm never collides with the toaster body.

## 3. Macro-Phase Script Blueprint
1. **Per bread slice (1 macro call)**: pinch the upper narrow edge (`jaw_z` ~1.5 cm below top edge, `yaw_deg` aligned across slice thickness so bread hangs cleanly vertical, `grip_range=(0.04, 0.75)`), lift high above `toaster_top_z + 0.14`, then call:
   `rt.insert_vertical(arm, slot_x, slot_y, entry_z, seat_z, yaw_deg=slot_yaw_deg, use_pbvs=True, observer_arm=obs_arm, target_rack_z=toaster_top_z, task_kind="make_toast", compliant_search=True)`
   Verify visually that the slice dropped cleanly inside the slot before starting slice 2.
2. **Lever press phase**: only AFTER both slices are visibly seated in their slots, call `rt.press_down(lever_arm, lx, ly, lever_top_z, lever_bottom_z)` (monitoring axial tracking residual to confirm the lever reached the bottom latch!), verify latch via `view_image`, then `rt.return_home()`.

## 4. Dedicated Perception & Motion Primitives
- `rt.segment(["bread", "toaster"])` + `rt.position_observer_arm(..., mode="insert")` + `rt.triangulate(..., max_reproj_px=8.0)`.
- `rt.insert_vertical(..., use_pbvs=True, task_kind="make_toast", compliant_search=True)`: aligns bread bottom edge to dark slot centerline and runs compliant micro-search if slot rim catches.
- `rt.press_down(arm, x, y, top_z, bottom_z, ...)`: vertical closed-gripper push to latch the toaster lever.
- `rt.release_and_retreat(arm, retreat_vec=[0, 0, 0.08], open_settle_steps=2)`: full open + hold + straight-up exit so fingers don't pull bread back out.

## 5. Failure-Mode Checklist
- **Check slice yaw vs slot axis**: bread is wide along one axis and thin along the other—mismatched yaw jams immediately on the slot rim.
- **Do NOT press the lever early**: pressing before both slices are seated wastes steps or ejects the toast; confirm both slices seated first, and confirm the lever stays latched down after retracting.
- **Whole-arm clearance**: keep toaster registered as an obstacle during picks so neither forearm nor wrist nudges/rotates the toaster.
