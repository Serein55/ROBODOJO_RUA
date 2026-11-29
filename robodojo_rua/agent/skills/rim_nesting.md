# Skill: Rimmed Container / Bowl Nesting in Clutter

Applies to: `stack_bowls_random`.

## Skill-Scoped Primitives (in addition to Core Tools)
- `rt.measure_rims(query="bowl")`: detect circular rimmed objects and fit true 3D rim centers (`center_xyz`), `radius_m`, `rim_z`, and radial pinch candidates (`grasp_candidates`).
- `rt.pick_rim(arm, center_xy, radius_m, rim_z, phi_deg=None, target_center_xy=...)`: radial thin-wall rim pinch (automatically picks an inward rim toward the arm's shoulder when `phi_deg=None`) returning `rim_pick["rim_offset_xy"]` and `rim_pick["yaw_deg"]`.
- `rt.place_concentric(arm, target_center_xy, target_rim_z, rim_offset_xy, yaw_deg, layer_dz=0.026)`: offset-compensated concentric nesting onto a base center.

## Key Practices
- Call `rims = rt.measure_rims("bowl")` FIRST and inspect `rims["overlay_path"]` to confirm the 3 bowls vs clutter distractors.
- **Choose a workspace-friendly base**: prefer a bowl comfortably inside one arm's downward workspace (avoid extreme rear-center or far-outer edges; relocate a base inward onto clear foreground space if needed).
- **Inward radial rim grasp**: always pinch the rim *radially* (one finger inside, one outside) using `rt.pick_rim(..., phi_deg=None, target_center_xy=base_center_xy)`—never pinch tangentially along the rim.
- Thin bowl walls settle around `grip ≈ 0.015–0.04` when firmly held—always confirm lift visually rather than assuming low opening means empty.
- Always use `rt.place_concentric(...)` so the bowl CENTER aligns over the base bowl, increasing `current_stack_rim_z` by ~1.5–2.0 cm per nested layer.
- For an opposite-side bowl, stage upright on an open, clutter-free central-foreground spot reachable by both arms, park/clear, then nest with the base-side arm.
