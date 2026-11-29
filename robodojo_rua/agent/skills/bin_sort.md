# Skill: Multi-Basket Category Sorting

Applies to: `classify_objects`.

## Skill-Scoped Primitives (in addition to Core Tools)
- `rt.place_in_bin_world(arm, tx, ty, rim_z=0.865, lean=True)` / `rt.place_in_bin(...)`: forward-leaned high-clearance transport and drop into rear baskets.

## Key Practices
- Count and classify every visible item via `rt.segment(...)` before moving; verify the total count and inspect for items partly occluded behind baskets.
- Choose a consistent one-to-one category-to-basket assignment that minimizes travel, handovers, and collisions; complete baskets left to right.
- Distinguish basket rim height vs floor height; use `rt.visual_diff` or clear head view to verify every item settled *inside* the rim (not caught on the lip) and check for mixed categories before finishing.
- Register baskets as obstacles if needed so nearby picks lift high first and clear the rims.
