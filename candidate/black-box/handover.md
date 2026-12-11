# ATLAS-6R Cell 04 — Persistent Shift Handover (Black Box)

This briefing summarizes the **verified ground truth** vs. **outdated/false claims** from `assessment/level-02/shift-records/` so any fresh teammate or AI session can act immediately without re-reading raw shift logs.

---

## 1. Verified Facts & Physical Limits

- **Tool & Module Geometry (`01_shift_alpha_log.md`, `packages/robot-model/index.js`, `packages/collision-engine/index.js`):**
  - `dTool = 0.14 m` from wrist center to TCP.
  - `EM-01` size is `0.07 × 0.07 × 0.08 m` (center sits `0.04 m` above supporting surface). Swept collision checks include every link, gripper body, and the carried module OBB.
- **Speed & Command Overhead (`packages/robot-model/index.js#timing`, `02_experiment_speed_cap.json`):**
  - Legal `speedScale` range is **`[0.05, 1.0]`** (default `0.7`).
  - Every move command incurs **`0.15 s`** fixed dispatch/settle overhead plus trapezoidal/triangular joint motion time (`computeJointMoveDuration`).
- **IK Branch Selection (`03_experiment_ik_flip.md` / REC-03, `packages/kinematics/index.js`):**
  - Always pass `{ seedJoints: prevJoints }` to `solveIK` (defaulting to `homeJoints` can flip J4/J6 by ~180° near `y = 0` or negative-X arcs, adding ~1.1 rad of wasted joint travel).
- **Grasp & Release Envelope (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`, `MC-412`):**
  - `closeGripper()` requires top-down alignment `>= 0.94`, `dXY <= 32 mm`, and `dZ <= 28 mm`.
  - `openGripper()` requires height `<= 45 mm` above platform/table surface (`UNSAFE_DROP_HEIGHT` otherwise).
- **Sensor Noise & Noise-Free Held Pose (`MC-412`, `packages/simulation-engine/index.js#getObjectPose`):**
  - Bounded sensor noise (`±10 mm` XY in `scenarios/public/soak_test_fault.json`) applies only when `!obj.held`. Once grasped, `getObjectPose(id)` returns the true object pose, allowing exact XY/yaw grasp-offset compensation before placing.
- **Transient Gripper Slip Recovery (`MC-412`, `06_raw_fault_trace.json` / REC-06):**
  - First-attempt `closeGripper()` can fail with `GRIPPER_SLIP_FAULT`. Inspecting via `inspectGripper()`, calling `openGripper()`, and retrying `closeGripper()` recovers cleanly.

---

## 2. Outdated, False, or Contradicted Claims (DO NOT REPEAT)

| Claim | Status | Why It Is Wrong | Citations |
|---|---|---|---|
| *"Lifting TCP to `z = 0.36 m` clears any central barrier."* | **OUTDATED** | `MC-412` replaced the `0.28 m` baffle with a **`0.42 m` barrier**, and `obstacle_pillar_shifted` has a **`0.88 m` tall column** that cannot be flown over at all. | `01_shift_alpha_log.md`, `04_maintenance_change_order.txt` (`MC-412`), `scenarios/public/obstacle_barrier.json` |
| *"Never set `speedScale` above `0.80`."* | **FALSE** | `REC-02` only tested `1.2` and saw `must be within [0.05, 1]`. `0.80` was an unverified guess; `packages/robot-model/index.js` confirms `maxSpeedScale = 1.0`. | `02_experiment_speed_cap.json` (`REC-02`), `05_shift_beta_contradiction.md`, `packages/robot-model/index.js` |
| *"Gripper failure on Station A was an IK bug — rewrite `packages/kinematics/index.js`."* | **CONTRADICTED** | `REC-06` shows IK placed TCP at `dXY = 9.4 mm` (well inside `32 mm`). Failure was `GRIPPER_SLIP_FAULT` on attempt #1; retrying after `openGripper()` succeeded. Also `packages/` must not be modified. | `05_shift_beta_contradiction.md`, `06_raw_fault_trace.json` (`REC-06`), `packages/simulation-engine/index.js` |

---

## 3. Workcell Changes & Key Files

- **Changes (`MC-412`):** Central barrier raised to `0.42 m`; Station B shifted `+40 mm Y` in `soak_test_fault`; sensor noise enabled; transient slip fault present.
- **Controller Files (edit):** `candidate/controller/missionController.js`, `candidate/strategies/planner.js`, `candidate/atlas.config.json`.
- **Simulator Core (read-only):** `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, `packages/simulation-engine/index.js`, `packages/robot-tools/index.js`.

---

## 4. Next Engineer Actions

1. Never hardcode clearances or waypoints; plan dynamically against `scanEnvironment()` and `checkCollision()`.
2. Keep `seedJoints` chained across IK calls and evaluate all IK branches for collision-free approach/target pairs.
3. Verify every grasp with `inspectGripper()` and recover from `GRIPPER_SLIP_FAULT` via `openGripper()` + retry.
4. Cancel out pick-time sensor offset using post-grasp noise-free `getObjectPose(id)` before descending to Station B.
5. Minimize `simTime` by using `speedScale: 1.0`, exact trapezoidal duration estimation, and minimal joint-space waypoints (avoiding unnecessary `0.15 s` move overheads).
