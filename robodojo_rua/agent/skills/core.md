# Core Manipulation Contract

> **Priority**: Follow the Task Skill below first when it specifies dedicated primitives or geometry rules.

## 1. Use the current view for the next action

Use the available RGB and calibration to choose the next reachable target. When the target and clearance are clear, execute a coherent guarded motion and use its arrival image to decide what follows. Use segmentation or size measurement when identity or scale affects that decision. Inspect the overlay when selecting among ambiguous detections. For a hidden or uncertain contact feature, use `rt.query_points`, an existing wrist view or `rt.wrist_align` as needed.

## 2. Plan through the motion gateway

Register visible obstacles along the intended path so the gateway can check clearance. Submit a clear approach with `rt.run(steps)`; the gateway checks the trajectory and remaining budget before issuing motion. Use a separate preview when it will help select between paths, diagnose a rejection or inspect uncertain clearance. Reuse its digest if executing the same plan. For difficult transfers, `rt.plan_pick_place_transfer` compares carry routes and `rt.solve_best_grasp_ik` can find tilted grasps. Pose quaternions use four floats in wxyz order; joint targets use six angles in `q`.

## 3. Execution, Verification & Budget Discipline
- Batch coherent phases (`pick -> carry -> place -> release_and_retreat`) via `rt.run` / `rt.place_world` / `rt.bimanual_move_to` instead of stop-and-go loops; pass `show=""` for free-space transits.
- Separate **motion `ok`**, **grasp hint (`gap_mm`)**, and **visual task completion**: NEVER declare success or stop with spare steps solely because `motion_ok=True`! Always verify trial-lift (`asymmetric_pinch`, `visual_diff`) and final physical end-state (e.g., lever fully at bottom, blocks inside pan, all items settled inside container, aligned row) on fresh unobstructed RGB. `pick_aligned` automatically registers `held_capsules` from detected size; for custom `pick_world`, pass `held_size_xyz` or call `rt.attach_held_object(...)` immediately after grasp confirmation so sweep collision checks protect the held object.
- CPU motion receipts expose `motion_ok`, `physical_state`, `next_allowed` and `remaining_after_home`. Registered held geometry survives Python restarts. Pass an episode-stable `object_id` to tube, slide or pick/place macros and the same ID to `rank_candidates` for cost-aware retries. For custom attempts call `rt.record_candidate_attempt(object_id, result, start_step=s0)`.
- Track target states explicitly (`located -> grasped -> placed -> verified`). After **2 failed attempts**, switch arm, grasp height/tilt, or staging strategy. Check `remaining_steps` and return-home budget before every major transfer; stop immediately on `episode_end == True`.
