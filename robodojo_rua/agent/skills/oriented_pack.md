# Skill: Oriented Packing into Containers

Applies to: `pack_objects_into_box`.

## Skill-Scoped Primitives (in addition to Core Tools)
- `rt.measure_container(query="cardboard box")`: separate an open container's interior floor cavity (`interior_center_xyz`, `safe_drop_bounds`, `floor_z`, `rim_z`) from its outer walls/flaps and auto-register the outer keep-out obstacle.
- `rt.place_in_container(arm, x, y, floor_z=None, yaw_deg=0.0, container=box, drop_clearance=0.042)`: clamp to safe interior bounds, rotate high above flaps, descend with stall-retract protection, release cleanly, and retract straight up.

## Key Practices
- **Measure the TRUE interior cavity vs raised flaps first (CRITICAL!)**:
  - Call `box = rt.measure_container("cardboard box")` FIRST and inspect its `overlay_path` with `view_image`!
  - The cardboard box has tall outward-flaring open flaps that inflate its outer bounding box; `box["interior_center_xyz"]` and `box["safe_drop_bounds"]` give the **actual interior floor cavity** strictly inside the walls (drawn in green/yellow), while `register_obstacle=True` automatically registers the outer flaps as a keep-out zone!
  - Call `rt.segment(["toy car", "hammer", "toothbrush", "shoe"])` to locate all 4 items, and inspect crops (`rt.crop` / `rt.collage`) to verify each object's **front vs back** (not just its long axis—a 180-degree flip satisfies lengthwise alignment but fails front-facing-left!):
    - Toy car: front headlights/hood faces left (`-X`).
    - Hammer: head vs handle—inspect clearly and orient front/head facing left (`-X`) per the task instruction.
    - Toothbrush: bristle head faces left (`-X`).
    - Shoe: toe box faces left (`-X`).
- **Grasp long objects near their GEOMETRIC MIDPOINT, lift high first**:
  - For long items (hammer, toothbrush), grasp near the **middle of the object's full length** (NOT near one end like the hammer head—otherwise the sticking-out tail will hit the box rim during descent!).
  - When grasping objects close to the box (hammer in front of box, toothbrush beside left flap): `rt.pick_world` / `rt.pick_aligned` automatically lift high first (`~0.94 m`) and descend straight vertically—never sweep diagonally at low height.
- **Arm assignment & safe front-center staging**:
  - Use the **same-side arm** as the box (e.g., if the box is on the left side, use the **left arm** for EVERY insertion into the box!).
  - For items on the opposite side (e.g., shoe and toy car on the right): pick with the right arm, lift high, stage cleanly in the open front-center tabletop well in front of the box (`x ≈ 0.02..0.08, y ≈ -0.22..-0.25`), retract high and `rt.park("right")` if needed, then let the **left arm** pick and insert into the box. Never lunge across the flaps with the opposite arm!
- **Safe container insertion (`rt.place_in_container`)**:
  - Always use `rt.place_in_container(arm, tx, ty, yaw_deg=..., container=box, drop_clearance=0.042)` instead of low open-loop drops! It automatically clamps `(tx, ty)` inside `box["safe_drop_bounds"]`, rotates high above the flaps (`~0.94 m`), descends with stall/rim-collision auto-retract, releases cleanly above the floor, and retracts straight up.
  - Because objects are elongated along X, keep `tx` close to `box["interior_center_xyz"][0]` (adjusted only slightly if grasp was off-center) and distribute the 4 items cleanly in Y (`sy_min .. sy_max`) inside `box["safe_drop_bounds"]` so neither end hits the left/right box walls!
  - After each release, inspect the box with `view_image` / `visual_diff` to verify the item lies lengthwise, front facing left, inside the box, and did not shift the box or earlier items.
