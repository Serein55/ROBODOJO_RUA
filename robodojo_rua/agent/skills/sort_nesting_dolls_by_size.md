# Skill: `sort_nesting_dolls_by_size`

## 1. Dynamic Scene Schema
- **Target objects**: 5 upright nesting dolls (matryoshka) scattered on the tabletop, measured via `sz = rt.measure_physical_size("doll")` -> perspective-invariant **`physical_height_mm`**, **`physical_diameter_mm`**, `base_xyz`, and `size_rank_desc` (1 = largest .. 5 = smallest).
- **Target line**: 5 evenly spaced horizontal slots `(slot_x[k], row_y)` from left (`-X`, smallest) to right (`+X`, largest), spacing `~0.095–0.11 m` so adjacent dolls and open gripper fingers never collide!

## 2. Layout-Adaptive Decision Tree
- **NEVER rank dolls by 2D pixel height** (near dolls look taller than far dolls!). ALWAYS rank by `sz["objects"]` sorted ascending by `(physical_height_mm, physical_diameter_mm)` -> `[doll_smallest .. doll_largest]`, and confirm visually on `sz["overlay_path"]`!
- Pick a clean open foreground row `row_y` (e.g. `y ≈ -0.14..-0.18`) that minimizes collisions with current doll positions.
- Assign left slots (`slot_x < 0`) to `"left"` arm and right slots (`slot_x >= 0`) to `"right"` arm; if a doll starts on the opposite side of its target slot (e.g., smallest doll starts far right), move it first to a clear central staging point (`table_regrasp(..., new_arm=slot_arm)`) before placing into its final slot.
- Use `rt.rank_candidates` to clear any doll currently occupying another doll's target slot FIRST!

## 3. Macro-Phase Script Blueprint
1. **Turn 1**: `sz = rt.measure_physical_size("doll", save_overlay="dolls_size.jpg")` + `rt.segment("doll")` -> inspect `dolls_size.jpg` to confirm all 5 dolls are accurately ranked smallest (`#5`) to largest (`#1`) and assign target slot coordinates `[slot_1 .. slot_5]` left-to-right.
2. **Per doll (1 macro call)**:
   `rt.execute_pick_place_macro(arm, [bx, by, jaw_z], [slot_x, row_y, jaw_z], symmetry="cylindrical", grip_range=(0.04, 0.90), min_reserve_steps=55)`
   For narrow/rounded dolls, pinch near mid-lower torso (`TABLE_Z + 0.38 * height_m`) with `pick_aligned` if head-view XY is slightly off. Verify upright placement after each doll.

## 4. Dedicated Perception & Motion Primitives
- `rt.measure_physical_size("doll")`: P1-2 tabletop-plane ray backprojection + vertical-line top intersection giving true perspective-free `physical_height_mm` & `physical_diameter_mm`!
- `rt.pick_aligned` / `rt.execute_pick_place_macro(..., symmetry="cylindrical")`: progressive close + 1.4 cm slip check + wrist-camera centering.
- `rt.table_regrasp(...)` / `rt.pull_closer(...)` for cross-side or far-rear dolls.

## 5. Failure-Mode Checklist
- **Perspective illusion**: ALWAYS trust `physical_height_mm` + `physical_diameter_mm` over raw pixel bbox height!
- **Top-heavy / tapered dolls**: pinching too high on the round head makes the doll pop out—grasp at mid-lower torso (`~35–45%` height) with progressive closing (`pick_world` default).
- **Adjacent slot clearance**: keep `>= 9.5 cm` X spacing between slots and lift straight up after release (`>= 10 cm`) so fingers don't knock over neighboring dolls!
- **Budget guard (1050 steps)**: ~150 steps/doll; reserve `>= 55` steps for `rt.return_home()`.
