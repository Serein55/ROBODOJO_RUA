# Skill: `make_toast`

## 1. Dynamic Scene Schema
- **Articulated appliance**: toaster body OBB (register with **tight** top margin `margin=0.015, extra_z=0.008`—NEVER `extra_z=0.035` or the virtual ceiling blocks `wrist_camera` during insertion/nudging!), two narrow top slots (`slot_1_xyz`, `slot_2_xyz`, `jaw_yaw_deg`, `slot_long_axis_deg`, `toaster_top_z` via gated two-view triangulation), and side push-down lever (`lever_top_xyz`, `lever_bottom_xyz`).
- **Bread rack**: inventory all 4 upright slices; always pick an exposed **outer** slice. Fill both slots cleanly, keep 2 unused slices upright on the rack, press the lever fully down, open both grippers (`>= 0.85`), and return home.

## 2. Target-Arm-First & Slot-Order Rules (CRITICAL!)
1. **Direct Carry First — NEVER handoff if the toaster-side arm can reach directly!**
   - Let `toaster_arm = "right" if toaster_x >= 0 else "left"`.
   - Identify the exposed outer bread slice **closest to the toaster** (NOT necessarily the farthest outer slice!).
   - Run **0-step** `rt.check_direct_carry(toaster_arm, pick_jaw_xyz, pick_yaw_deg, entry_jaw_xyz, seat_jaw_xyz, slot_yaw_deg)` BEFORE picking!
   - If `direct_ok == True`: **DO NOT handoff!** Use `toaster_arm` directly (`pick_bread_slice` -> align over slot -> vertical descent -> release & full open). Direct carry saves ~250–350 steps and avoids handoff offset errors!
   - **ONLY if `direct_ok == False`** (toaster-side arm genuinely cannot reach any exposed outer slice, e.g., rack at far `-X` and toaster at far `+X`): pick with the rack-side arm (`donor`) and call `cands = rt.generate_handoff_candidates(donor, entry_jaw_xyz, slot_yaw_deg)` -> `plan = rt.plan_handoff(donor, cands, annotate=True)`. NEVER hand-write 100+ brute-force handoff dicts in Python!
   - After `finish_handoff`, if the idle `donor` arm hovers above the bread rack and blocks the head view, park or retract it clear.
2. **Far-Slot-First Ordering**:
   - Always fill the slot **farther from the working arm's shoulder first** (e.g., if `right` arm inserts, fill the **left** slot first, then the **right** slot), so slice 2 never travels over or collides with seated slice 1.
3. **2D Slot Centering (BOTH Thickness AND Longitudinal Long-Axis!)**:
   - Bread length along the slot is almost equal to slot inner length (~1–1.5 cm slack!). After handoff or side grasp, the jaw is often offset along the slice's long axis.
   - At `entry` (2–3 cm above `toaster_top_z`), inspect the calibrated wrist/head views and check **BOTH front and back ends of the bread slice against BOTH ends of the slot**! Shift XY along `slot_long_axis_deg` AND `jaw_yaw_deg` so the **bread slice's geometric center** (not the jaw center) sits centered over the slot before descending.
   - Prefer the 180°-equivalent `slot_yaw_deg` (from `check_direct_carry["slot_yaw_deg"]`) that points `wrist_camera` **outward away from the toaster/seated slice**.
   - **If a slice sits high/tilted on one end after release**: the high end is caught on the slot rim! Lift straight up 3 cm, shift **1.5–2.5 cm toward the LOW end** along the slot's long axis, confirm both ends project inside the slot, then descend again—NEVER re-drop at the same XY!
4. **Full-Open After Retreat (`opening = 1.0` once clear!)**:
   - Always use `pre_open=0.40` (~23 mm, NEVER `>= 0.45`) when picking a single ~14 mm slice off the rack so fingers never straddle two slices or a rack bar.
   - During slot release, you may open narrowly (`opening=0.40`) while inside the tight slot to avoid bumping the neighboring slice, **but `rt.release_and_retreat(..., opening=0.40, full_open_after_retreat=True)` (default `True`) MUST finish with `opening=1.0` once lifted clear** so the gripper opens `>= 0.85` and cleanly registers the seated slice!

## 3. Macro-Phase Script Blueprint (Zero Source-Reading Needed)
Core signatures (do NOT grep `robot_motion.py`/`task_primitives.py`; use `inspect.signature` only if needed):
- `rt.calibrate_toaster_slots(cam_a, uv_a1, uv_a2, cam_b, uv_b1, uv_b2, *, st=None, save_prefix="toaster_slots")` -> `{slot_1_xyz, slot_2_xyz, jaw_yaw_deg, slot_long_axis_deg, toaster_top_z}`
- `rt.check_direct_carry(target_arm, pick_jaw_xyz, pick_yaw_deg, entry_jaw_xyz, seat_jaw_xyz, slot_yaw_deg)` -> `{direct_ok, arm, pick_quat, pick_yaw_deg, pick_tilt_deg, slot_quat, slot_yaw_deg, reason}`
- `rt.pick_bread_slice(arm, rough_xyz, yaw_deg, *, slice_top_z=None, pre_open=0.40, lift_dz=0.14)`
- `rt.generate_handoff_candidates(donor, entry_jaw_xyz, slot_yaw_deg, *, donor_jaw_xyz=None, donor_quat=None, receiver_dz=-0.055, max_candidates=18)`
- `rt.plan_handoff(donor, candidates, *, pre_open=0.40, expected_gap_mm=(6.0, 23.0), annotate=False)` / `rt.execute_handoff(plan)` / `rt.finish_handoff(engaged, *, entry=None)`
- `rt.insert_vertical(arm, x, y, entry_z, seat_z, *, yaw_deg=0.0, quat=None, clearance=0.055, use_pbvs=False, task_kind="make_toast", compliant_search=True, annotate_preview=False)` (supports high carry up to `1.12 m` and soft-toast contact guard `min_gap_mm=1.0, allow_widen=True`!)
- `rt.release_and_retreat(arm, retreat_vec=None, *, open_settle_steps=2, post_lift_z=None, opening=1.0, full_open_after_retreat=True)`
- `rt.press_down(arm, x, y, top_z, bottom_z, *, yaw_deg=0.0, quat=None)`

### Step-by-Step Workflow
1. **Perceive & Calibrate Slots (1 fast observer move)**:
   - Call `rt.segment(["bread", "toaster"], save_overlay="toast_seg.jpg")` on head view; inspect overlay and register the confirmed toaster body with `margin=0.015, extra_z=0.008` (tight top!).
   - Move the idle/non-toaster arm with `rt.position_observer_arm(obs_arm, toaster_top_xyz, mode="insert")` to get a clean second view of the two slots, then call `rt.calibrate_toaster_slots(...)` and inspect its overlay.
   - Isolate the exposed outer bread slices from the initial wrist view (or head crop) — if head `rt.segment` merged the 4 slices, run `rt.segment(["bread"], cam=f"{arm}_wrist")` or inspect a zoomed wrist grid crop.
2. **Decide Direct vs Handoff (0 steps) & Seat Slice 1 (Far Slot First)**:
   - Call `dc = rt.check_direct_carry(toaster_arm, outer_nearest_xyz, slice_yaw_deg, far_entry_xyz, far_seat_xyz, slot_jaw_yaw)`.
   - **If `dc["direct_ok"]`**: pick directly with `toaster_arm` (`pre_open=0.40`), carry to `far_entry_xyz` (using `dc["slot_quat"]`), inspect wrist view to verify 2D centering (thickness + both front/back ends inside slot!), descend to `far_seat_xyz` under `rt.motion_guards(contact_ids=["toaster"], contact=True)` (with `min_gap_mm=1.0, allow_widen=True`), and call `rt.release_and_retreat(..., opening=0.40, full_open_after_retreat=True)`.
   - **If not `dc["direct_ok"]`**: pick outermost slice with rack-side `donor` (`pre_open=0.40`), call `cands = rt.generate_handoff_candidates(donor, far_entry_xyz, slot_jaw_yaw)` -> `plan = rt.plan_handoff(donor, cands, annotate=True)` -> `engaged = rt.execute_handoff(plan)` -> confirm receiver wrist grasp -> `rt.finish_handoff(engaged)` -> check 2D bread-end alignment over slot -> descend & `release_and_retreat(..., opening=0.40, full_open_after_retreat=True)`.
3. **Seat Slice 2 (Near Slot) -> Press Lever -> Return Home**:
   - Confirm Slice 1 is seated deeply and upright (top crust nearly flush / only ~2–3 cm above center divider) before starting Slice 2.
   - Repeat Direct-First (or fast handoff) for Slice 2 into the remaining slot. Confirm BOTH slices are seated deeply and 2 slices remain upright on the rack.
   - Scope `rt.motion_guards(contact_ids=["toaster"], contact=True)`, press the side lever fully down with `rt.press_down(...)`, retract and verify the lever stays latched down and both slices remain seated.
   - Call `rt.return_home()` (both grippers `>= 0.85`).

## 4. Failure-Mode Checklist
- **Do NOT waste steps on unnecessary handoff**: always run 0-step `rt.check_direct_carry` first!
- **Soft bread compression**: never use strict `keep_gap_mm` lower bound `>= 4 mm` during slot descent—use `min_gap_mm=1.0, allow_widen=True`.
- **If a slice falls flat on the table**: NEVER waste steps trying to re-grasp a flat 1.5 cm slice—pick one of the remaining upright slices on the rack (remember 2 unused slices must remain upright on the rack!).
- **Do NOT press the lever early**: confirm BOTH slices are fully seated before pressing the lever.
