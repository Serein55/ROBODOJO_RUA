# Skill: `classify_objects`

## 1. Dynamic Scene Schema
- **Target containers**: 3 baskets arranged left to right (`basket_left`, `basket_mid`, `basket_right`), each with `center_xyz`, `rim_z`, and keep-out footprint registered via `rt.register_obstacle_from_detection(...)`.
- **Movable objects**: all loose tabletop items segmented via `rt.segment(...)`, grouped into 3 semantic categories, verifying total count and checking behind/beside baskets or grippers for partially occluded items.
- **Visual-First Semantic Classification (CRITICAL — NEVER trust GroundingDINO labels alone!)**:
  - Open-vocabulary detectors (`rt.segment`) echo whatever text prompt you feed them and WILL assign high scores to wrong classes (e.g. scoring a small metallic toy tank as `"yellow action camera"`!). Use `rt.segment` **only for localization/bboxes**, NEVER as the final semantic classifier.
  - For every small, shiny/metallic, or visually ambiguous item, **inspect a close-up wrist-camera crop directly with `view_image`** before choosing its basket, and explicitly verify physical structure (e.g., wheels/tracks/turret/barrel -> toy vehicle; lens/rectangular body/shutter -> camera; clip/nib/long cylindrical shaft -> pen/utensil).
  - **Outlier check before dropping**: if N items in a tentative group look nearly identical (e.g. 3 matte black cameras) and 1 candidate looks structurally very different, STOP and re-verify that item from a close-up wrist view before placing it in that basket!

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
- **Prevent bounce-outs & rim snags**:
  - `rt.place_in_bin_world` defaults to gentle low `drop_clearance=0.015 m` (`max_tcp_step_mm=8.0` on descent) so hard small items (cameras/watches) settle inside rather than bouncing over the back rim.
  - **Spread drops laterally inside each basket**: NEVER drop the 2nd item directly on top of the 1st item! Offset drop X by `±0.045 m` inside the basket interior (e.g. `basket_cx - 0.045` for item #1, `basket_cx + 0.045` for item #2, `basket_cx` for item #3) so every item lands on flat empty basket floor and cannot ricochet out over the back wall!
- **Escaped item behind a basket (40–50 step recovery cap!)**: if an item bounces behind a rear basket wall where the rim blocks a clean vertical grasp, cap recovery to **at most 1 previewed attempt (<= 50 steps)** — if it is still not cleanly grasped, **STOP chasing it immediately** and finish the remaining unobstructed category baskets first to lock in 40 points, only retrying the escaped item with leftover steps!
- **Soft/plush or slippery items**: avoid combining two fragile grasps in one coupled bimanual lift batch (if one side triggers `grasp_lost`, it aborts both arms) — pick & confirm lift one arm at a time when grasping plush figurines or glossy pens.
- **Budget guard (1100 steps)**: reserve `>= 55` steps for `rt.return_home()`.
