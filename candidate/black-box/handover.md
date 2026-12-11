# PROJECT ATLAS — Engineering Black Box (Shift Handover)

> **Purpose:** Give any fresh engineer or AI chat immediate, source-verified context on ATLAS-6R Cell 04 without re-reading raw shift logs or repeating debunked assumptions.

---

## 1. Verified Technical Facts & Physical Limits

All numbers below are verified directly against protected simulator source files (`packages/`):

- **Robot Geometry (`packages/robot-model/index.js`):**
  - Base height `d1 = 0.32 m`, upper arm `L2 = 0.42 m`, forearm `L3 = 0.38 m` (max shoulder-to-wrist reach = `0.80 m`), tool length `dTool = 0.14 m`.
  - Workspace box: `X ∈ [-0.75, 0.85]`, `Y ∈ [-0.80, 0.80]`, `Z ∈ [0.0, 1.15] m`.
- **Speed & Timing (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`):**
  - Valid `speedScale` range is **`[0.05, 1.0]`** (default `0.7`). Values `> 1.0` fail with `SPEED_LIMIT_EXCEEDED`.
  - Every move command adds `0.15 s` dispatch/settle overhead; linear Cartesian moves also add `0.25 / speedScale` s ramp overhead; `openGripper()` / `closeGripper()` take `0.35 s`.
- **Carried Module & Swept Collisions (`packages/collision-engine/index.js`):**
  - `EM-01` measures `0.07 × 0.07 × 0.08 m` (half-height `0.04 m`). Swept collision checks evaluate all arm link capsules, the gripper body, and the carried module OBB.
- **IK Continuity (`REC-03`, `03_experiment_ik_flip.md`, `packages/kinematics/index.js`):**
  - Always pass `{ seedJoints: prevJoints }` to `solveIK` along sequential paths so `solveIK` stays on the nearest joint branch instead of flipping J4/J6 by ~180° near `y = 0` or negative-X arcs.
- **Grasp & Release Limits (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`, `01_shift_alpha_log.md`):**
  - Top-down alignment `cos >= 0.94`, `graspRadiusXY = 0.032 m` (`32 mm`), `graspToleranceZ = 0.028 m` (`28 mm`).
  - Safe release requires `dropHeight <= 0.045 m` (`45 mm`) above the supporting surface (higher triggers `UNSAFE_DROP_HEIGHT`) and destination `dXY <= 0.025 m` (`25 mm`).
- **Fault & Sensor Noise Behavior (`MC-412`, `REC-06`, `packages/simulation-engine/index.js`):**
  - `soak_test_fault.json` enables bounded unheld sensor noise (`maxPositionError = 0.010 m`; `MC-412` states `<= 0.012 m`) and 1st-attempt `GRIPPER_SLIP_FAULT`.
  - Once grasped (`held == true`), `getObjectPose()` sets `uncertainty.enabled = false` and reports exact held position.

---

## 2. Workcell Changes & Scenarios

1. **`MC-412` (`04_maintenance_change_order.txt`):** Replaced `0.28 m` barrier with `0.42 m` partition (`scenarios/public/obstacle_barrier.json`), shifted Station B `+40 mm Y` (`scenarios/public/soak_test_fault.json`), enabled bounded optical noise, and documented intermittent Station A `GRIPPER_SLIP_FAULT`.
2. **Level 2 Corridor (`scenarios/public/efficiency_corridor.json`):** Adds `lower_baffle` (`[0.50, 0.0, 0.14]`, `size=[0.20, 0.08, 0.28]`, top `z = 0.28 m`) and `overhead_duct` (`[0.56, 0.0, 0.68]`, `size=[0.20, 0.12, 0.12]`, `z = 0.62..0.74 m`), creating an efficient mid-height corridor between `z = 0.28 m` and `z = 0.62 m`.

---

## 3. Outdated, False, and Misdiagnosed Claims (Do NOT Repeat)

| Status | Old Claim & Source | Actual Verified Truth & Citation |
|---|---|---|
| **Outdated / Obsolete** | "`baffle_main` is `0.28 m` tall; `z = 0.36 m` clears any central barrier." (`01_shift_alpha_log.md`) | Barrier was upgraded to **`0.42 m`** in `MC-412` (`04_maintenance_change_order.txt`), and `obstacle_pillar_shifted.json` has a `0.88 m` pillar. Always plan dynamically from `scanEnvironment()`. |
| **False / Contradicted** | "Safe maximum `speedScale` is `0.80`; do not exceed `0.80`." (`REC-02`, `05_shift_beta_contradiction.md`) | `REC-02`'s own error message states `[0.05, 1]`, and `packages/robot-model/index.js` sets `maxSpeedScale = 1.0`. Only `1.2` failed. |
| **Misdiagnosed / Incorrect** | "`closeGripper()` failed due to IK inaccuracy; rewrite `packages/kinematics/index.js`." (`05_shift_beta_contradiction.md`) | `REC-06` (`06_raw_fault_trace.json`) proved IK was accurate (`dXY = 9.4 mm << 32 mm`). Failure was `GRIPPER_SLIP_FAULT`; `openGripper()` + `closeGripper()` succeeded on attempt #2. Never edit `packages/`. |
| **Outdated Status** | "`GRIPPER_SLIP_FAULT` recovery not yet implemented." (`MC-412`, `07_open_questions.md`) | Resolved in Level 1 Python controller (`candidate/controller/mission_controller.py`), which passed `soak_test_fault` in `assessment/results.json`. |

---

## 4. Key Code Files & Next Actions

- **Protected Core (DO NOT EDIT):** `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, `packages/simulation-engine/index.js`, `scenarios/public/`.
- **Frozen Level 1 Baseline:** `candidate/controller/mission_controller.py`, `candidate/strategies/motion_planner.py`, `candidate/experiments/custom_obstacle.json`, `candidate/notes/level-01-answers.md`.
- **Level 2 Next Actions:**
  1. Capture untouched Level 1 baseline across all 6 scenarios into `candidate/experiments/baseline_metrics.json`.
  2. Build isolated Level 2 optimized controller/planner (`mission_controller_v2.py` + `motion_planner_v2.py`) using `speedScale <= 1.0`, sequential `seedJoints`, streamlined slip recovery, compact approaches, and mid-corridor routing.
  3. Benchmark (`--compare-baseline`), run `npm run validate -- --level 2`, restore `candidate/atlas.config.json` to preserve Level 1 freeze, and document results in `candidate/experiments/OPTIMIZATION_NOTES.md` and `candidate/notes/level-02-answers.md`.
