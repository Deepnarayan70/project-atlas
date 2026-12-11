# Level 2 Optimization Notes (`mission_controller_v2.py` & `motion_planner_v2.py`)

## 1. Initial Performance Bottlenecks (from Untouched Level 1 Baseline)

Captured in `candidate/experiments/baseline_metrics.json` (`2` seeded runs per scenario, `startSeed=100`):
- **Aggregate Baseline:** `avgSimTime = 7.3382 s`, `avgJointMovement = 10.5609 rad`, `avgPathLength = 2.0224 m`, `avgCommandCount = 9.5` (`12/12` pass, `0` collisions, `0` violations).
- **Identified Bottlenecks:**
  1. **Conservative `speedScale`:** Level 1 used `TRANSIT_SPEED = 0.85`, `LIFT_SPEED = 0.60`, and `APPROACH_SPEED = 0.50` even though `ROBOT_MODEL.timing.maxSpeedScale = 1.0` (`REC-02` proved `0.80` was a false limit).
  2. **IK Wrist-Flip Branch on `efficiency_corridor` (`13.3233 rad`):** In Level 1, direct swept-path testing accepted an `8.118 rad` flipped transport branch (`Δq` jump in `efficiency_corridor`) instead of taking the clean `~2.6 rad` mid-height corridor route between `lower_baffle` (`z <= 0.28 m`) and `overhead_duct` (`z >= 0.62 m`).
  3. **Linear Move Overhead & Tall Approach Heights:** `moveToPose(mode="linear")` adds `0.25 / speedScale` s ramp overhead on every vertical pick/place move (`0.50 s` at `speedScale = 0.5`), and `0.12 m` / `0.16 m` approach clearances added unnecessary vertical travel.
  4. **Extra Slip-Recovery & Post-Place Retract Commands:** On `soak_test_fault` (`9.3622 s`, `13` commands), `GRIPPER_SLIP_FAULT` triggered a full retract + re-descend (`+2` moves), even though `REC-06` showed the TCP is already aligned inside the grasp zone. Post-place retraction also added `+1` move (`~0.79 s`) after `openGripper()` already satisfied all mission criteria.

## 2. Optimization Hypothesis

If we:
1. Raise pre-checked `speedScale` to `1.0` across transit, lift, and short approach moves;
2. Penalize flipped IK branches and minimize actual trapezoidal segment duration (`+ 0.15 s` command overhead) inside `motion_planner_v2.py`, while explicitly generating vertical corridor-gap waypoints;
3. Use pre-checked `move_joints` for short vertical moves (`0.07 m` pick clearance, `0.09 m` place clearance) and skip redundant post-place retract; and
4. Retry `close_gripper()` in place after `open_gripper()` on `GRIPPER_SLIP_FAULT` (retracting only if the error is `OBJECT_NOT_IN_RANGE` or `GRASP_ALIGNMENT_ERROR`),

then cycle time, joint travel, path length, and command count will all decrease substantially while maintaining `100%` pass rate, `0` collisions, `0` violations, and `0.00 mm` placement error.

## 3. Before-and-After Benchmark Comparison

Command: `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline`

| Scenario | Level 1 Time (s) | Level 2 Time (s) | Level 1 Joint (rad) | Level 2 Joint (rad) | Level 1 Path (m) | Level 2 Path (m) | Level 1 Cmds | Level 2 Cmds | Collisions / Violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | 6.3744 | **4.4021** | 7.6290 | **6.6690** | 1.8767 | **1.5970** | 8 | **7** | 0 / 0 |
| `obstacle_barrier` | 6.9196 | **4.9342** | 10.2591 | **10.1343** | 2.0346 | **1.9707** | 9 | **8** | 0 / 0 |
| `obstacle_pillar_shifted` | 7.0501 | **5.0167** | 11.2970 | **10.0983** | 1.9413 | **1.6697** | 9 | **8** | 0 / 0 |
| `obstacle_inner_block` | 6.9554 | **5.5963** | 9.3297 | 9.4311 | 1.9276 | 1.9456 | 9 | 9 | 0 / 0 |
| `efficiency_corridor` | 7.3675 | **5.4416** | 13.3233 | **8.1621** | 1.9756 | **1.7151** | 9 | 9 | 0 / 0 |
| `soak_test_fault` | 9.3622 | **5.6494** | 11.5272 | **10.3793** | 2.3784 | **1.9932** | 13 | **10** | 0 / 0 |
| **Aggregate (12 runs)** | **7.3382** | **5.1734** | **10.5609** | **9.1457** | **2.0224** | **1.8152** | **9.5** | **8.5** | **0 / 0** |

### Percentage Improvements vs. Baseline
- **Simulated Cycle Time (`avgSimTime`):** **`+29.50%` faster** (`7.3382 s` → `5.1734 s`; validator single-seed suite: `+29.45%`)
- **Total Joint Movement (`avgJointMovement`):** **`+13.40%` reduction** (`10.5609 rad` → `9.1457 rad`; validator suite: `+14.17%`)
- **End-Effector Path Length (`avgPathLength`):** **`+10.25%` shorter** (`2.0224 m` → `1.8152 m`)
- **Command Count (`avgCommandCount`):** **`+10.53%` fewer commands** (`9.5` → `8.5`)
- **Placement Error (`dXY`):** `0.00 mm` across all 6 validated scenarios (`<= 25.0 mm` tolerance)

## 4. Safety, Trade-Offs & Limitations

- **Safety preserved:** All `speedScale` values stay `<= 1.0`, every segment is pre-checked via `check_collision()` (with `0.004 m` transit margin first, `0.0 m` fallback), release height stays `8 mm` above resting center (`<< 45 mm` limit), and `soak_test_fault` passes across tested seeds (`1`, `77`, `100`, `101`).
- **Trade-offs accepted:**
  1. Stopping right after verified `open_gripper()` at Station B saves ~`0.7–0.8 s` and 1 command, assuming any subsequent pick cycle lifts vertically before lateral travel.
  2. Using pre-checked `move_joints` for short vertical descents eliminates the `0.25 s` linear ramp overhead while introducing `< 1 mm` XY arc curvature (well inside `32 mm` grasp and `25 mm` place envelopes).
  3. Retrying `close_gripper()` in place on `GRIPPER_SLIP_FAULT` relies on the TCP already being aligned; if a fault were `OBJECT_NOT_IN_RANGE`, `_pick_object_with_recovery()` still executes the full retract-and-reapproach path.
