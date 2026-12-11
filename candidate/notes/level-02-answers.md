# Level 2 Engineering Questionnaire Answers

## 1. Black Box Design

I built a zero-dependency persistent handover under `candidate/black-box/` consisting of `handover.json` (structured into `verified_facts`, `physical_limits`, `workcell_changes`, `outdated_claims`, `false_claims`, `misdiagnosed_issues`, `key_files`, `next_actions`, and `source_references`), `handover.md` (human- and LLM-readable summary), and `black_box.py` (a CLI supporting `--summary`, `--query`, and `--verify` that reads directly from disk). Separating machine-readable JSON from a plain-English Markdown brief and a disk-backed CLI lets both engineers and fresh AI chats retrieve cited facts across process restarts without re-reading raw shift logs.

## 2. Contradictions Caught

1. **Speed cap myth (`REC-02` & `05_shift_beta_contradiction.md`):** Shift Beta claimed `speedScale = 0.80` was the safe maximum. Checking the error string inside `02_experiment_speed_cap.json` (`"must be within [0.05, 1]"`) and `packages/robot-model/index.js` (`maxSpeedScale: 1.0`) proved `1.0` is the true limit (only `1.2` failed).
2. **IK blame & obsolete barrier height (`05_shift_beta_contradiction.md` & `01_shift_alpha_log.md`):** Shift Beta blamed `packages/kinematics/index.js` for a Station A grasp failure, whereas `06_raw_fault_trace.json` (`REC-06`) showed IK accuracy was `dXY = 9.4 mm` (`<< 32 mm`) and the actual error was `GRIPPER_SLIP_FAULT`. Likewise, Shift Alpha's `z = 0.36 m` clearance over a `0.28 m` barrier was obsoleted by `MC-412` (`04_maintenance_change_order.txt`), which upgraded the barrier to `0.42 m`.

## 3. Optimization Hypothesis & Result

My Level 1 baseline (`candidate/experiments/baseline_metrics.json`, 12 runs across all 6 scenarios) averaged `7.3382 s` simTime, `10.5609 rad` joint movement, `2.0224 m` path length, and `9.5` commands—held back by conservative speeds (`0.50–0.85`), an `8.118 rad` IK wrist-flip branch in `efficiency_corridor`, linear ramp overheads (`0.25 / speedScale`), and extra slip-recovery/post-place retract moves. In isolated Level 2 modules (`candidate/controller/mission_controller_v2.py` and `candidate/strategies/motion_planner_v2.py`), I enabled `speedScale = 1.0`, added time-plus-joint-continuity A* scoring with vertical corridor-gap waypoints (`REC-03`), used pre-checked joint moves for short descents, compacted approaches, removed post-place retract, and retried `GRIPPER_SLIP_FAULT` in place (`REC-06`). Benchmarking (`--compare-baseline`) improved aggregate metrics to `5.1734 s` (`+29.50%` faster), `9.1457 rad` (`+13.40%` less joint travel), `1.8152 m` (`+10.25%` shorter path), and `8.5` commands (`+10.53%` fewer), with `0` collisions, `0` violations, and `0.00 mm` placement error (`npm run validate -- --level 2` passed all 9 checks).

## 4. Trade-Offs & Continuity

Accepting `speedScale = 1.0`, skipping post-place retraction after verified release, and using joint-space micro-moves instead of linear ramps trims cycle time by nearly 30% at the cost of `< 1 mm` XY arc curvature on short vertical descents and requiring the next pick cycle to lift before lateral travel (all while keeping full swept collision checking and `0.004 m` transit safety margins). Testing `python candidate/black-box/black_box.py --summary`, `--query`, and `--verify` in fresh processes confirmed a brand-new session gets exact physical limits, debunked claims, cited files, and next actions immediately from disk.
