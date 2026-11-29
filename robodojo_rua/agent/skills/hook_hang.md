# Skill: Hook Hanging

Applies to: `hang_mugs`.

## Skill-Scoped Primitives (in addition to Core Tools)
- `rt.plan_hook_hang(arm, mug_xy, handle_xy, mug_radius, peg_base_xyz, peg_tip_xyz, rim_z=None)`: pure-kinematics planner! Takes your measured mug/handle/peg geometry and returns exact `grasp_xy`, `grasp_z`, `pick_yaw_deg`, `hang_yaw_deg`, `mid_yaw_deg`, `start_xyz`, `end_xyz` (automatically solving the 90° handle-hole alignment `h_target ⊥ b_xy` pointing away from the working shoulder and selecting the J6-safe 180°-symmetric yaw!). **ALWAYS call this instead of hand-calculating yaw or handle offsets!**
- `rt.slide_and_release(arm, start_xyz, end_xyz, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, quat=None, settle_dz=-0.015, retreat_xyz=None, pause_before_slide=False)`: auto-parks any extended open idle arm -> continuous-IK-safe smooth carry to `start_xyz` -> optional visual alignment pause (`pause_before_slide=True`) -> fine stall-safe slide onto branch -> closed-gripper support settle -> release -> clean vertical-up (for top rim pinch) or outward retreat!
- `rt.vertical_line_z(u, v, pole_x, pole_y)`: exact 3D height of any pixel on the vertical rack pole (avoids monocular depth smoothing thin floating poles/branches into the table!).
- `rt.pick_and_stand_upright(...)` / `rt.stand_upright(...)` / `rt.radial_approach_yaw(arm, target_xy)`: right a tipped mug if lying horizontally.
- `rt.tool_contact_offset(pose, local_offset_m)`: track handle-loop center relative to jaw center.

## Key Practices
- **Accurate 3D branch localization (CRITICAL — do NOT trust `depth_3d` on thin floating pegs!)**:
  - Monocular depth smooths thin floating wooden branches into the tabletop behind them.
  - Measure the rack base center `(pole_x, pole_y)` on the tabletop (`TABLE_Z`), then use `rt.vertical_line_z(u, v, pole_x, pole_y)` for branch-pole junctions AND **two-view triangulation** (`rt.triangulate(uv_head, head_cam, uv_wrist, wrist_cam)`) from one clear wrist snapshot near the rack to get millimeter-accurate 3D `tip_xyz` and 3D branch direction (including upward tilt ~30-35°!).
  - Prefer lower-tier branches first (well inside the arms' comfortable height & reach).
- **CRITICAL 3D GEOMETRY — Handle Hole Axis is PERPENDICULAR (`90°`) to Handle Direction `h_dir`!**:
  - For an upright mug, the handle protrudes radially along `h_dir` (from mug center toward handle) in a vertical plane, so its **THROUGH-HOLE opens perpendicular to `h_dir` (`n_hole ⊥ h_dir`)**!
  - **NEVER** point `h_dir` straight toward the branch (`h_dir // b_xy`) — sliding along the branch would ram the closed outer spine of the handle head-on into the peg tip!
  - **REQUIRED ALIGNMENT**: For a branch pointing horizontally along unit vector `b_xy = (bx, by)` (from pole toward tip), orient the upright mug so **`h_dir ⊥ b_xy` (`90°`)**, choosing whichever of `(-by, bx)` or `(by, -bx)` points **AWAY from the working arm's shoulder** (i.e. maximizes `h_dir · (tip_xy - shoulder_xy)` — for left/right `±X` branches, this is **`h_dir = (0, +1)` toward the back wall `+Y`**!).
  - Why this solves BOTH geometry and joint limits at once:
    1. The handle's through-hole axis `n_hole` is **strictly parallel to `b_xy`**, so sliding inward along `-b` passes the peg tip straight through the center of the handle loop!
    2. The **opposite-handle grasp point `-h_dir` faces directly toward the robot/shoulder** (e.g. `-Y` front rim/wall), allowing a natural zero-twist grasp with maximum reach and zero rack collision!
- **MANDATORY: Same-Side Priority + Default `down_quat` Opposite-Rim Pinch (NO low `side_quat` sweeps!)**:
  - **Pair same-side mug + same-side arm + same-side lower branch** (left arm hangs left-side mug on a left-facing branch; right arm hangs right-side mug on a right-facing branch; NEVER cross the midline while holding a mug).
  - **DEFAULT directly to `down_quat` opposite-rim pinch** at `-h_dir` (jaw-opening axis radial along `h_dir`, one finger inside and one outside the rim wall, `opening=0.0` clamped firm). Do **NOT** waste steps on low tabletop `side_quat` side-grasps (they sweep/tip mugs across the table and hit low-Z wrist IK limits). Only use `rt.pick_and_stand_upright(...)` if a mug is already lying horizontally.
  - Because `down_quat` allows pure axial `J6` rotation without wrist limits, you can grasp the opposite rim at the mug's current yaw, lift cleanly, and smoothly rotate `yaw_deg` (via `rt.reorient_in_hand` or `rt.slide_and_release`) so `h_dir` lands perpendicular (`90°`) to `b_xy` pointing away from the shoulder! (Or if a large yaw turn > 100° is needed, do a quick tabletop re-orient first.)
  - Use `rt.slide_and_release(...)` (continuous cosine S-curve streaming—no stop-and-go jerking!) rather than manual multi-stop `reach` loops when carrying a held mug.
- **Verify Before Slide -> Slide Along Branch -> Support-Check -> Clean Retreat**:
  - **ALWAYS** call `plan = rt.plan_hook_hang(arm, mug_xy, handle_xy, mug_radius, peg_base_xyz, peg_tip_xyz, rim_z=rim_z)` (on retries too — NEVER fall back to hand-estimating yaw!).
  - Pick with `rt.pick_world(arm, plan["grasp_xy"][0], plan["grasp_xy"][1], jaw_z=plan["grasp_z"], yaw_deg=plan["pick_yaw_deg"])`. If `plan["needs_two_step_turn"]` is True, smoothly rotate through `plan["mid_yaw_deg"]` first via `rt.reorient_in_hand(arm, rt.down_quat(plan["mid_yaw_deg"]))`.
  - Call `rt.slide_and_release(arm, plan["start_xyz"], plan["end_xyz"], yaw_deg=plan["hang_yaw_deg"], pause_before_slide=True)` (auto-parks any extended idle arm first!).
  - **Pre-slide height & alignment check (CRITICAL — DO NOT INVERT Z SIGN!)**: Save a tight head zoom crop with `rt.pixel_of_cam(peg_tip_xyz)` marked on it. Confirm the handle sits on the `+h_target` (back) side with its open hole facing `tip_xyz`. In the head image (`v` increases downward): if the handle hole appears **BELOW** the peg tip (`v_handle > v_peg`), the mug is **TOO LOW — RAISE `dz = +0.015..+0.025 m`** (NEVER lower `z` when the handle is under the peg!). Apply one `(dx, dy, dz)` shift to BOTH `start_xyz` and `end_xyz` if off, then execute `rt.slide_and_release(arm, adj_start, adj_end, yaw_deg=plan["hang_yaw_deg"], pause_before_slide=False)`!
  - Confirm via `view_image` / `rt.visual_diff` that the mug hangs independently before moving to the next mug.
- **Step & time-budget discipline**:
  - Keep initial rack + mug calibration fast (<= 2 tool turns / ~25 steps: 1 head `segment` + 1 wrist snapshot for branch triangulation), then immediately hang the closest unobstructed same-side mug first so at least one mug is securely hung early!
  - Budget ~200 steps per mug; always reserve ~45 steps (or >=25s wall time) for `rt.return_home()` so every hung mug is scored cleanly.
