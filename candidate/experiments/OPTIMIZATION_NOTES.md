# Level 2 Efficiency Optimization Notes

## 1. Saved Level 1 Baseline (`candidate/experiments/baseline_metrics.json`)
Measured via:
`npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --save-baseline`

- **Aggregate (12 runs):** `pass=12/12`, `avgTime=5.2263s`, `avgJoint=8.8365rad`, `avgPath=1.8018m`, `avgCmds=8.33`
- **`baseline`:** `4.5714s` | `6.9015rad` | `1.6899m` | `7 cmds`
- **`efficiency_corridor`:** `5.5572s` | `8.1057rad` | `1.7277m` | `9 cmds`

## 2. Bottlenecks Diagnosed
1. **Unnecessary intermediate stopping waypoints (`prePick`, `lift`, `prePlace`):** Each `moveJoints` call pays `0.15s` fixed dispatch/settle overhead plus full trapezoidal ramp-up/down from zero velocity.
2. **Heuristic L1/velocity cost mismatch:** Planner via-point selection did not model ATLAS-6R's exact trapezoidal/triangular acceleration ramp (`computeJointMoveDuration`) + `0.15s` command overhead.
3. **Redundant J6 rotation when orientation is unconstrained:** Keeping fixed world `yaw` when `destination.yawTolerance === null` forced `J6` to counter-rotate against `J1`.

## 3. Optimizations Implemented
- Replaced `estimateMoveCost` in `candidate/strategies/planner.js` with `computeExactMoveDuration` matching `packages/robot-model/index.js` + `0.15s` overhead.
- Planned direct collision-free `startQ -> pickQ` and `curQ -> placeQ` trajectories in `candidate/controller/missionController.js`, falling back to vertical pre-pick/pre-place staging + `shortcutPath` only when required.
- Added mid-corridor gap via-points (`0.5 * (obs1.topZ + obs2.botZ)`) and tighter clearance levels (`obs.topZ + 0.09m`) for `efficiency_corridor` and multi-obstacle scenes.
- Evaluated wrist-saving `placeYaw` candidates when `destination.yawTolerance == null`.

## 4. Before / After Results (`npm run benchmark -- --compare-baseline`)
- **Aggregate (12 runs):** `pass=12/12` | `avgTime=3.8698s` (**+25.96%**) | `avgJoint=7.8379rad` (**+11.3%**) | `avgPath=1.5989m` (**+11.26%**) | `avgCmds=5.83` (**+30.01%**) | `collisions=0`
- **`baseline`:** `4.5714s -> 2.8945s`, `7 -> 4 cmds`, `dXY=0.0mm`
- **`efficiency_corridor`:** `5.5572s -> 3.9107s`, `9 -> 6 cmds`, `dXY=0.0mm`
- **`soak_test_fault`:** `5.8163s -> 4.1486s`, `10 -> 7 cmds`, `dXY=0.0mm`

## 5. Trade-Off Accepted
Direct trajectories and tighter obstacle clearances reduce vertical margin compared to fixed `140 mm` hover staging, but every segment remains strictly checked by `checkCollision({ fromJoints, toJoints })` (including all arm links, gripper, and carried module OBB), preserving `0` collisions and `0` constraint violations across all 6 scenarios and `custom_dual_gate`.
