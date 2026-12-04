# Skill: `stack_blocks`

## 1. Dynamic Scene Schema
- **Target objects**: 3 cubes/blocks on the tabletop, measured via `rt.segment("block")` + `rt.measure_physical_size("block")` -> `base_xyz` (zero-depth-drift tabletop ray backprojection), `physical_height_mm` (`height_m`), `size_xy_m`, and `grasp_yaw_deg`.

## 2. Layout-Adaptive Decision Tree
- Inspect `overlay_path` to confirm all 3 blocks and their true physical edge lengths (`3–4 cm`, may differ!).
- **Choose the base block dynamically**: prefer the largest (or widest) block already comfortably inside one arm's workspace (`dist` to shoulder `0.28..0.44 m`, uncluttered) so you avoid spending ~200 steps relocating a base unless all 3 blocks sit at extreme edges. Before moving, compare total step cost of candidate base + arm assignments via 0-step `place_world(..., preview_only=True)`.
- Rank the other 2 blocks via `rt.rank_candidates(..., target_xy=base_xy, symmetry="box")` — stack same-side blocks directly; for an opposite-side block outside reach, stage upright in center-front (`table_regrasp(..., new_arm=base_arm)`) and stack with `base_arm`.

## 3. Macro-Phase Script Blueprint
For each block to stack (1 clean Python call):
```python
p = rt.pick_aligned(arm, "block", block["center_xyz"], jaw_z=block["recommended_jaw_z"], yaw_deg=block["grasp_yaw_deg"])
if p["ok"] and p["grasped_hint"]:
    drop_z = current_tower_top_z + 0.5 * block["height_m"] + 0.005
    rt.place_aligned(arm, [base_xy[0], base_xy[1], drop_z], yaw_deg=base_yaw, align_query="block", gentle_dz=0.035, support_obstacle="base_block")
```
- **Use `support_obstacle="<base_id>"`** when placing onto a registered base/tower obstacle instead of deleting the base obstacle: this allows ONLY the held block capsule to contact the support surface while keeping exact finger, wrist, and arm collision checks active!
Verify vertical alignment & stability via `view_image`/`visual_diff` and update `current_tower_top_z += block["height_m"]`.

## 4. Dedicated Perception & Motion Primitives
- `rt.measure_physical_size("block")` & `rt.segment("block")`: true physical block heights (mm) and tabletop contact XY.
- `rt.pick_aligned` & `rt.place_aligned(..., align_query="block")`: eye-in-hand wrist-camera closed-loop alignment before descending (millimeter centering on the tower top!).
- `rt.execute_pick_place_macro(..., symmetry="box")` / `rt.table_regrasp(...)`.

## 5. Failure-Mode Checklist
- **Account for different cube edge lengths**: ALWAYS compute `drop_z = current_tower_top_z + 0.5 * held_height_m + 0.005` instead of assuming identical block sizes.
- **Avoid toppling the tower**: lift straight up cleanly after release (`release_lift >= 0.09`) and never approach diagonally at low Z.
- **Budget guard (550 steps)**: ~130 steps/layer; always reserve `>= 50` steps for `rt.return_home()`.
