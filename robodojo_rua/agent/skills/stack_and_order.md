# Skill: Stacking & Size Ordering

Applies to: `stack_blocks`, `sort_nesting_dolls_by_size`.
Uses Core Tools only (`rt.segment`, `rt.depth_3d`, `rt.wrist_align`, `rt.pick_aligned`, `rt.place_aligned`, `rt.pick_world`, `rt.place_world`, `rt.visual_diff`).

## Key Practices
- **Measure true 3D physical sizes before choosing order/heights**:
  - Use `rt.segment(...)` + calibrated 3D `height_m` and `size_xy_m` rather than guessing equal sizes from 2D pixels.
  - For `stack_blocks`: cubes may differ in edge length (e.g., 3–4 cm). Measure each cube's `height_m` and `top_xyz`. Pick a reachable, unobstructed base (or relocate one to a clear central spot first). Place layer $k$ at `base_top_z + held_height_m / 2` (accounting for where the jaws pinched the cube) and use `rt.wrist_align` above the tower before descending.
  - For `sort_nesting_dolls_by_size`: rank the 5 dolls by calibrated 3D `height_m` (not raw pixel height, which suffers perspective distortion). Allow generous wrist clearance between adjacent dolls.
- **Avoid nudging nearby objects**:
  - Approach vertically above the target (`approach_dz >= 0.06`), pre-align with wrist camera before descending, and lift smoothly straight up before lateral carry.
  - Park the idle arm only if it blocks the camera view or transport path.
