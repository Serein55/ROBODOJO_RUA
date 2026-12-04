# Pack objects into the open box

Pack the toy car, hammer, toothbrush and shoe lengthwise. The grille, hammer head, bristles and toe must face left. Inspect the head crop and the active wrist to distinguish the two ends. Leave room for the remaining items and for withdrawal. Finish with both arms home and both grippers fully open.

## Measure the box and choose a grasp

1. Call `box = rt.measure_container("cardboard box", safe_margin_m=0.028)` and segment the items. Check the overlay against the visible floor, front wall and raised side flaps. The four `entry_walls` include individual heights and yaw estimates. If a flap is underestimated or the interior is partly hidden, correct the wall geometry from the current calibrated views before attempting a crossing. Re-measure if the box moves.
2. Choose a reachable lane from the visible interior. Start with a feasible same-side grasp when available. Use a stable midpoint grasp, confirm the object moved with the fingers on the trial lift, and register a measured jaw-local envelope, including any part hanging below or beyond the fingers. An off-center grasp needs its real offset. Keep this envelope through the carry.
3. When changing arms, stage in free space in front of the box. With `rt.table_regrasp`, continue only after `ok` and `handed_off` are both true. With a manually staged handoff, confirm pickup in the receiver wrist image and check the measured gap.

## Enter from above a clear edge

Use `rt.place_in_container` for the **first carry into the box and each subsequent entry**, including after a manually programmed grasp. `rt.execute_pick_place_macro(..., container=box)` uses the same planner. For a custom sequence, preview the entry with the library before moving:

```python
entry = rt.place_in_container(
    arm, tx, ty, yaw_deg=place_yaw, container=box,
    held_size_xy=item_size_xy, held_half_z=item_half_height,
    preview_only=True,
)
if entry["ok"]:
    print(entry["entry_route"], entry["edge_top_z"], entry["crossing_z"], entry["release_z"])
    # This executes the checked lift, crossing and guarded descent while holding.
    result = rt.run(entry["steps"], guards=entry["guards"],
                    observation_id=entry["observation_id"], plan_digest=entry["plan_digest"])
```

The default call without `preview_only` also releases and retreats. For the last item pass `final_release=True`. The preview-only plan ends with the object still held; check the execution receipt and visible support before opening.

- The planner first lifts outside the box and checks the direct crossing against the measured wall or flap top along that path. The payload, fingers, wrist camera and forearm must clear the edge. When that route is blocked or unreachable, it previews a detour outside the robot-facing front wall and enters over that edge. Both candidates include the descent. Check `entry_attempts` for the offending link or unreachable waypoint.
- Crossing height and release height serve different purposes. Choose the drop pose using the visible support and the distance the object hangs below the jaws. A deep descent can wedge the fingers even after a successful crossing. A high release can overturn an unsupported object.
- If both routes fail, keep holding. Recheck the measured walls, grasp offset, lane and box location. If the reported collision involves the idle arm (e.g. `left.gripper/held.hammer`), call `rt.park(idle_arm)` immediately instead of repeating posture tweaks! A smaller payload envelope, a lower side crossing or deleting a visible flap solely to pass preview invalidates the clearance check.
- Stop a descent on tracking loss. Verify the updated box and object pose before another approach. After the last release, move to an unobstructed view and verify in RGB that ALL 4 items (including slim items like the toothbrush and occluded hammer) lie fully inside the box with fronts facing left before calling `rt.return_home()`. Reserve the gateway's estimated home cost. Preserve full opening through retreat and use `home(release=True)` or `rt.return_home()`.
