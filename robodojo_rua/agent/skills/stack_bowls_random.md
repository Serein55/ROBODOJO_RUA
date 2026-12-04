# Skill: `stack_bowls_random`

## 1. Dynamic Scene Schema
- **Target objects**: 3 circular bowls among tabletop clutter, measured via `rims = rt.measure_rims("bowl")` -> true 3D rim centers (`center_xyz`), `radius_m`, `rim_z`, and inward radial pinch points (removes oblique outer-wall perspective bias!).
- **Clutter / obstacles**: register any tall nearby distractors via `rt.register_obstacle_from_detection(...)` if they lie on the carry corridor.

## 2. Layout-Adaptive Decision Tree
- Inspect `rims["overlay_path"]` to confirm the exact 3 bowls vs distractors.
- **Choose the base bowl dynamically (NEVER hardcode a fixed base!)**: pick the bowl most comfortably inside one arm's downward workspace (`dist` to shoulder `0.28..0.44 m`, uncluttered). If ALL 3 bowls sit near extreme edges, relocate one bowl to a clear central-foreground spot first as the base.
- Rank the remaining 2 bowls with `rt.rank_candidates(..., target_xy=base_xy, symmetry="rim")`.
- **Far rear-center bowl handling (e.g. `layout=1`!)**: `rt.pick_rim(..., phi_deg=None)` automatically sweeps 12 rim azimuths (`0°, ±30°..180°`) and `0°..32°` forward-tilted IK with 0-step collision precheck before committing. If all azimuths still return `suggest_pull_closer=True`, immediately call `rt.pull_closer(arm, bowl_xy, pull_dist=0.12)`, re-run `rt.measure_rims("bowl")`, and pick cleanly!
- **Opposite-side bowl**: first check whether its same-side arm can reach the base directly (`place_world(..., preview_only=True)`); only stage upright onto a clear central-foreground spot via `rt.table_regrasp` / `rt.place_world` when direct placement is unreachable.

## 3. Macro-Phase Script Blueprint
For each bowl to nest (1 clean Python call):
```python
p = rt.pick_rim(arm, bowl["center_xyz"][:2], bowl["radius_m"], bowl["rim_z"], target_center_xy=base_xy)
if p.get("suggest_pull_closer"):
    rt.pull_closer(arm, bowl["center_xyz"][:2], pull_dist=0.12)
elif p["ok"] and p["grasped_hint"]:
    rt.place_concentric(arm, base_xy, current_stack_rim_z, p["rim_pick"]["rim_offset_xy"], p["rim_pick"]["yaw_deg"], layer_dz=0.026)
```
**Check seating levelness IMMEDIATELY after Layer 1 release** (before fetching the 3rd bowl): inspect the head/wrist view to confirm the nested bowl sits level inside the base rim; if one edge is caught/tilted, gently tap/seat it right away before incrementing `current_stack_rim_z += 0.018`.

## 4. Dedicated Perception & Motion Primitives
- `rt.measure_rims("bowl")`: oblique-camera rim circle fit for true 3D rim centers and radii.
- `rt.pick_rim(arm, center_xy, radius_m, rim_z, phi_deg=None, target_center_xy=base_xy)`: inward radial thin-wall pinch (1 finger inside, 1 outside) with P1-1 forward-tilt IK & P1-3 progressive close + 1.4 cm slip check.
- `rt.place_concentric(arm, base_xy, current_stack_rim_z, rim_offset_xy, yaw_deg, layer_dz=0.026)`: offset-compensated concentric nesting.
- `rt.pull_closer(arm, bowl_xy, pull_dist=0.12)` & `rt.table_regrasp(...)`.

## 5. Failure-Mode Checklist
- **NEVER pinch tangentially along a bowl rim**: always pinch radially (`pick_rim` handles this).
- **Thin walls settle at `grip ≈ 0.015–0.04`**: do not mistake low opening for empty—confirm lift via `grasped_hint` and `visual_diff`.
- **Budget guard (800 steps)**: reserve `>= 55` steps for `rt.return_home()`.

If a micro-lift returns `needs_grasp_review`, compare the original rim patch with the current head and side views before carrying. Use `rt.cached_observation(before_observation_id)` and `rt.dual_verify_grasp(..., held_uv=...)` with corresponding points on the lifted rim. Keep the measured jaw-to-rim offset for placement.
