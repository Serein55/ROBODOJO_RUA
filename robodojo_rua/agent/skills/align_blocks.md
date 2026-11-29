# Skill: `align_blocks`

## 1. Dynamic Scene Schema
- **Tool**: triangular set square / ruler (`ground_contact_xyz`, `long_axis_yaw_deg`, pushing straight-edge endpoints `(L_edge_xy, R_edge_xy)`).
- **Target objects**: 3 blocks (`ground_contact_xyz` on `TABLE_Z` via P1-2 tabletop ray backprojection) — MUST be pushed into one straight aligned row **without lifting any block**!

## 2. Layout-Adaptive Decision Tree
- Determine which side of the blocks the set square currently sits on, and compute the normal push direction `push_dir` from the ruler's straight edge toward the blocks.
- Choose **two balanced outer-edge push contact points** along the back edge of the ruler (left contact for `"left"` arm, right contact for `"right"` arm) so bimanual pushing translates the ruler straight forward without spinning it!
- Compute push stroke distance so the ruler sweeps past the farthest block and aligns all 3 cubes flush against the straight edge.

## 3. Macro-Phase Script Blueprint
1. **Turn 1**: `rt.segment(["set square", "ruler", "block"])` -> inspect overlay, compute left & right push start/end points along `push_dir` at `z = TABLE_Z + 0.015`.
2. **Turn 2 (Single coordinated push)**: call `rt.bimanual_push(left_start_xyz, left_end_xyz, right_start_xyz, right_end_xyz, ...)` -> inspect result frame to confirm all 3 blocks form a straight collinear row; do at most 1 short touch-up push if one block lags, then `rt.return_home()`.

## 4. Dedicated Perception & Motion Primitives
- `rt.segment(...)` (using zero-depth-drift `ground_contact_xyz` for tabletop alignment).
- `rt.bimanual_push(left_start_xyz, left_end_xyz, right_start_xyz, right_end_xyz, ...)` & `rt.push_stroke(...)`.

## 5. Failure-Mode Checklist
- **NEVER lift any block**: the task strictly requires aligning by pushing with the set square.
- **Avoid spinning the ruler**: keep left and right contact points symmetric along the back edge and push strictly parallel.
- **Tight 200-step budget**: complete the main push in `<= 1` macro call (~40–60 steps) and reserve `>= 35` steps for `rt.return_home()`.
