# Skill: Precision Vertical Insertion & Articulated Mechanisms

Applies to: `insert_tubes`, `make_toast`.

## Skill-Scoped Primitives (in addition to Core Tools)
- `rt.pick_and_stand_upright(arm, x, y, jaw_z, top_dir_xy, target_xy=..., min_grip=0.05)`: 1-call horizontal grasp + fail-fast empty-grasp check + two-stage singularity-free upright turn into shoulder-radial `side_quat`.
- `rt.grasp_yaw_for_top_dir((dx, dy))`, `rt.radial_approach_yaw(arm, target_xy)`, `rt.stand_upright(arm, target_xy=..., flip_top=False)`: composable uprighting helpers.
- `rt.insert_vertical(arm, x, y, entry_z, seat_z, auto_radial_side=True, roll_deg=0.0)`: radial-tracking staged vertical insertion with contact-stall auto-retract and cap-safe horizontal pull-back.
- `rt.press_down(arm, x, y, top_z, bottom_z, ...)` (for articulated levers like `make_toast`).

## Key Practices
- **Singularity-free grasp & uprighting (`pick_and_stand_upright` -> `insert_vertical`)**:
  - `insert_tubes`:
    1. Locate each tube's shaft and determine the 2D direction `top_dir_xy = (dx, dy)` pointing from the tapered bottom toward the **cap** (top end) from head/crop images.
    2. Call `rt.pick_and_stand_upright(arm, grasp_x, grasp_y, jaw_z, top_dir_xy, target_xy=(hole_x, hole_y), min_grip=0.05)`! In ONE call it computes the exact `grasp_yaw_for_top_dir`, grasps across the bare shaft below the cap, fail-fast aborts if empty (saving steps!), and smoothly executes the two-stage singularity-free wrist turn into shoulder-radial `side_quat` (`J5 ≈ 0`) with the cap pointing straight UP!
    3. Inspect the returned head+wrist image to confirm the cap faces UP and measure the vertical distance from jaw center to tube bottom (`bottom_below_jaw_m`, typically ~6-8 cm when pinched just below the cap).
  - `make_toast`: pinch the upper narrow edge of one bread slice, keep it upright with narrow edge aligned to the toaster slot, and guide the bottom edge in first.
- **Hole/slot localization**:
  - Use `rt.segment` / `rt.depth_3d` (and `rt.triangulate` from two camera views when precision < 5 mm is needed) to locate each free opening's exact 3D `(hole_x, hole_y, rack_top_z)`.
  - Compute `entry_z = rack_top_z + bottom_below_jaw_m + 0.01` and `seat_z = rack_top_z + bottom_below_jaw_m - 0.065` so the tube bottom genuinely enters >5 cm below the rack top before release!
- **Contact-safe radial-tracking insertion**:
  - Call `rt.insert_vertical(arm, hole_x, hole_y, entry_z, seat_z, auto_radial_side=True, roll_deg=roll)`! It smoothly interpolates lateral carry in `<= 2 cm` steps while continuously tracking shoulder-radial `approach_yaw` (avoiding continuous-IK limits!), descends with contact-stall auto-retract, opens wide, and pulls back horizontally clear of the cap before lifting!
  - If `blocked=True`, inspect the wrist/head image to measure the XY offset between the tube bottom and the hole mouth, shift `(hole_x, hole_y)` by that delta, and retry—never force downward.
  - For `make_toast`: verify both slices remain seated, then use `rt.press_down` on the lever and verify the lever stays latched down before returning home.
