# Make toast

## Pick the first slice

Locate an exposed outer crust in the current head or wrist RGB and estimate the grasp at its visible height. If the toaster lies along the route, register its visible body with a tight top margin (`margin=0.015, extra_z=0.008`). Choose a reachable arm, preferring the toaster-side arm when the approach is clear. Submit the approach, pinch and trial lift together. Include a high waypoint in that batch if needed for clearance.

If the gateway rejects the approach, use its reason to adjust the path or choose the rack-side arm and a handoff. When choosing between plausible routes, `rt.check_direct_carry` screens sampled poses and `rt.preview` checks a candidate trajectory. Move an observer wrist only if the available images cannot resolve a feature needed for the next move.

Pinch the upper edge of a single slice with a narrow initial opening (typically `0.40`). Aim across the thickness near the center of its long edge. At the existing trial-lift endpoint, inspect the wrist image, `gap_mm`, and `res.get("asymmetric_pinch")` (`finger_diff_mm > 4 mm`): the slice should follow upright, with both fingertips spanning its faces symmetrically and its center under control. If `asymmetric_pinch=True` or it visibly hangs from one edge, lower it back onto the rack support and recenter before long travel. A nonzero total gap alone cannot establish centering.

## Carry, align and release

Register the measured held-slice extent with `rt.attach_held_object` for collision previews. On closed-gripper transport moves with a registered slice, the gateway monitors the gap automatically. Carry to a clear hover above the farther slot and use the arrival view to align the slice. Inspect the current RGB if the gateway reports `grasp_lost`. Keep unused slices upright on the rack. If one falls, track it separately; filling a slot with a spare still leaves the fallen slice to recover.

If the bread ends and slot rim are clear at hover, align and descend. If slot depth or identity is still ambiguous, triangulate the same two physical centers in two calibrated images from one observation. Keep their order consistent. For a head/left-wrist pair:

```python
measurement = rt.calibrate_toaster_slots({
    "head": {"centers": [far_head_uv, near_head_uv]},
    "left_wrist": {"centers": [far_wrist_uv, near_wrist_uv]},
}, obs=observation)
if measurement["ok"]:
    far_xyz, near_xyz = measurement["slot_centers_xyz"]
    jaw_yaw = measurement["jaw_yaw_deg"]
```

Click each image independently. Reprojecting an assumed 3D point into both images can give zero reprojection error even when the original point was wrong. Fill the slot farther from the inserting shoulder first. Align the bread's bottom edge with the slot and verify both ends fall inside the opening along its length. Use the observed slice-to-jaw offset for descent. Keep the neighboring slice and the wrist camera clear.

Descend vertically, narrow-open in the slot if needed, then use `rt.release_and_retreat(..., opening=0.40, full_open_after_retreat=True)` for clearance and full opening. Inspect the released slice in RGB. If one end catches on the rim, regrasp, clear the lip, correct the longitudinal offset using the visible ends and reseat. After both slices stay seated, press the observed lever all the way down with `rt.press_down(arm, lx, ly, top_z, bottom_z, overdrive_m=0.008, contact_obstacle="toaster", preview_only=False)` (do NOT shrink the whole toaster obstacle — `contact_obstacle` allows fingertip contact ONLY during the press leg!). **CRITICAL LEVER LATCH CHECK**: NEVER treat `press_down()["ok"] == True` as latched! Inspect the post-retract head RGB (`view_image`) to verify the lever knob rests at the **very bottom** of the vertical black slot (no black gap visible below the knob) and stays down after retraction. If any black slot remains below the knob (e.g. only 75% pressed) and spare steps remain, immediately re-press `10–15 mm` lower before calling `rt.return_home()` with both grippers open.
