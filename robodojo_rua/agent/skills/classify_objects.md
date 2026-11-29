# Skill: `classify_objects`

## 1. Dynamic Scene Schema
- **Target containers**: 3 baskets arranged left to right (`basket_left`, `basket_mid`, `basket_right`), each with `center_xyz`, `rim_z`, and keep-out footprint registered via `rt.register_obstacle_from_detection(...)`.
- **Movable objects**: all loose tabletop items segmented via `rt.segment(...)`, grouped into 3 semantic categories, verifying total count and checking behind/beside baskets for partially occluded items.

## 2. Layout-Adaptive Decision Tree
- Choose a consistent one-to-one category-to-basket mapping that minimizes cross-midline handoffs (e.g., category mostly on the left -> left basket, category mostly on the right -> right basket).
- Sort items per basket using `rt.rank_candidates(items, target_xy=basket_xy)` — clear unobstructed same-side items first!
- For an item that belongs to the opposite-side basket (outside comfortable single-arm reach across the table): pick with its same-side arm, transfer via center-front `rt.table_regrasp(..., new_arm=basket_arm)`, then drop with `basket_arm`.

## 3. Macro-Phase Script Blueprint
For each item (1 clean Python call):
```python
p = rt.pick_aligned(arm, item["label"], item["center_xyz"], jaw_z=item["recommended_jaw_z"], yaw_deg=item["grasp_yaw_deg"])
if p["ok"] and p["grasped_hint"]:
    rt.place_in_bin_world(arm, basket["center_xyz"][0], basket["center_xyz"][1], rim_z=basket["rim_z"], lean=True)
```
Inspect `verify_image` / `visual_diff` to confirm the item dropped *inside* the basket rim (not perched on the lip) before advancing.

## 4. Dedicated Perception & Motion Primitives
- `rt.segment(...)` + `rt.register_obstacle_from_detection(...)`: locate items & register basket rims as 3D keep-out boxes (whole-arm capsule checked!).
- `rt.pick_aligned(...)`: wrist-camera centering + progressive close + 1.4 cm slip early-check.
- `rt.place_in_bin_world(arm, tx, ty, rim_z=0.865, lean=True)`: forward-leaned high-clearance transport and clean drop into rear baskets.
- `rt.table_regrasp(...)` / `rt.pull_closer(...)`.

## 5. Failure-Mode Checklist
- **Missed/occluded items**: re-scan the entire tabletop with `rt.segment` near the end to ensure zero items were left behind or dropped outside a basket.
- **Rim snags**: distinguish basket rim height (`~0.865 m`) from tabletop; always drop with `drop_clearance >= 0.035 m` strictly inside the rim.
- **Budget guard (1100 steps)**: reserve `>= 55` steps for `rt.return_home()`.
