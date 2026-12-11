/**
 * PROJECT ATLAS — Candidate Mission Controller (Optimized for Level 2)
 *
 * Dynamic, collision-free, fault-tolerant, cycle-time-optimized pick-and-place
 * mission controller for ATLAS-6R. Pure ES module (browser + headless Node compatible).
 */

import {
  planJointPath,
  selectBestTargetIK,
  selectApproachAndTargetIK,
  estimatePathCost,
  shortcutPath,
} from '../strategies/planner.js';

// Step helper: sequentially execute every waypoint after index 0 (current posture)
function executeJointPath(tools, waypoints, speedScale) {
  for (let i = 1; i < waypoints.length; i++) {
    const res = tools.moveJoints(waypoints[i], { speedScale });
    if (!res.ok) return res;
  }
  return { ok: true, code: 'OK' };
}

// Step helper: convert joint-space waypoints to 3D TCP points via FK for dashboard preview
function publishPathPreview(tools, waypointLists) {
  const pts = [];
  for (const list of waypointLists) {
    for (const q of list) {
      const fk = tools.computeFK(q);
      if (fk.ok) pts.push(fk.data.tcp.position);
    }
  }
  if (pts.length >= 2) {
    tools.setPlannedPath(pts);
  }
}

export async function runMission(tools, context = {}) {
  // Step 1: Scan workcell state dynamically and use max legal speedScale (1.0 per robot-model)
  const env = tools.scanEnvironment().data;
  const dest = env.destination;
  const targetId = dest.targetObjectId;
  const speedScale = 1.0;

  // Step 2: Ensure gripper jaws start open before approaching the target module
  if (tools.inspectGripper().data.state !== 'open') {
    tools.openGripper();
  }

  // Step 3: Read target module pose (may include bounded sensor noise while unheld) and start joints
  const objRes = tools.getObjectPose(targetId);
  if (!objRes.ok) {
    return { ok: false, error: objRes, missionStatus: tools.getMissionStatus().data };
  }
  const obj = objRes.data;
  const startQ = tools.getJointPositions().data;

  // Step 4a: Try a direct collision-free pick path first (skips extra pre-pick stops & 0.15s overhead)
  const pickDirect = selectBestTargetIK(tools, obj.position, [obj.yaw], startQ);
  let pickPlan = null;

  if (pickDirect.ok) {
    const directPath = planJointPath(tools, startQ, pickDirect.joints, env, { yaw: obj.yaw });
    if (directPath.ok) {
      pickPlan = directPath;
    }
  }

  // Step 4b: Fall back to vertical pre-pick staging + greedy shortcutting if direct transit collides
  if (!pickPlan) {
    for (const dz of [0.12, 0.16, 0.08]) {
      const approachPos = [obj.position[0], obj.position[1], obj.position[2] + dz];
      const pair = selectApproachAndTargetIK(tools, approachPos, obj.position, obj.yaw, startQ);
      if (!pair.ok) continue;
      const toApp = planJointPath(tools, startQ, pair.approachJoints, env, { yaw: obj.yaw });
      if (toApp.ok) {
        pickPlan = {
          ok: true,
          waypoints: shortcutPath(tools, [...toApp.waypoints, pair.targetJoints]),
        };
        break;
      }
    }
  }

  if (!pickPlan || !pickPlan.ok) {
    return {
      ok: false,
      error: { code: 'PICK_PLAN_FAILED', message: 'No collision-free pick trajectory found.' },
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // Step 5: Publish planned pick trajectory preview and move to the grasp pose
  publishPathPreview(tools, [pickPlan.waypoints]);
  let moveRes = executeJointPath(tools, pickPlan.waypoints, speedScale);
  if (!moveRes.ok) {
    return { ok: false, error: moveRes, missionStatus: tools.getMissionStatus().data };
  }

  // Step 6: Close gripper and verify grasp; recover cleanly from GRIPPER_SLIP_FAULT or range errors
  const maxGraspAttempts = 5;
  let grasped = false;
  for (let attempt = 1; attempt <= maxGraspAttempts; attempt++) {
    const closeRes = tools.closeGripper();
    const gState = tools.inspectGripper().data;
    if (closeRes.ok && gState.holdingObjectId === targetId) {
      grasped = true;
      break;
    }

    // Open jaws before retrying so the next grasp attempt starts cleanly
    tools.openGripper();

    // If out of grasp envelope, re-sample pose and re-align TCP before retrying
    if (closeRes.code === 'OBJECT_NOT_IN_RANGE') {
      const fresh = tools.getObjectPose(targetId);
      if (fresh.ok) {
        const ikRe = tools.solveIK(
          tools.createTopDownPose(fresh.data.position, fresh.data.yaw),
          { seedJoints: tools.getJointPositions().data }
        );
        if (ikRe.ok) {
          tools.moveJoints(ikRe.data.joints, { speedScale });
        }
      }
    }
  }

  if (!grasped) {
    return {
      ok: false,
      error: { code: 'GRASP_FAILED', message: `Failed to grasp ${targetId} after ${maxGraspAttempts} attempts.` },
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // Step 7: Once held, getObjectPose() is noise-free; compute TCP-to-module graspOffset to cancel pick error
  const heldObj = tools.getObjectPose(targetId).data;
  const currentTcp = tools.getEndEffectorPose().data.position;
  const curQ = tools.getJointPositions().data;
  const graspOffset = [
    heldObj.position[0] - currentTcp[0],
    heldObj.position[1] - currentTcp[1],
    heldObj.position[2] - currentTcp[2],
  ];

  // Step 8: Build candidate placement yaws (exact yaw if constrained; wrist-saving yaws if unconstrained)
  const yawCandidates = [];
  if (dest.yawTolerance != null) {
    yawCandidates.push(obj.yaw + ((dest.yaw || 0) - heldObj.yaw));
  } else {
    const destAngle = Math.atan2(dest.position[1], dest.position[0]);
    const j1Delta = destAngle - curQ[0];
    yawCandidates.push(obj.yaw + j1Delta, obj.yaw, 0);
  }

  // Step 9: Evaluate each candidate yaw, compensate graspOffset, and pick the lowest-cost collision-free plan
  let bestPlacePlan = null;
  let bestPlaceCost = Infinity;

  for (const placeYaw of yawCandidates) {
    // Rotate the XY grasp offset by deltaYaw so the module center lands exactly on dest.position
    const deltaYaw = placeYaw - obj.yaw;
    const cY = Math.cos(deltaYaw);
    const sY = Math.sin(deltaYaw);
    const rotatedOffset = [
      cY * graspOffset[0] - sY * graspOffset[1],
      sY * graspOffset[0] + cY * graspOffset[1],
      graspOffset[2],
    ];
    const placeTcpPos = [
      dest.position[0] - rotatedOffset[0],
      dest.position[1] - rotatedOffset[1],
      dest.position[2] - rotatedOffset[2],
    ];

    // Step 9a: Try direct collision-free transit to placement pose first
    const placeDirect = selectBestTargetIK(tools, placeTcpPos, [placeYaw], curQ);
    if (placeDirect.ok) {
      const directPlan = planJointPath(tools, curQ, placeDirect.joints, env, { yaw: placeYaw });
      if (directPlan.ok) {
        const cost = estimatePathCost(directPlan.waypoints, speedScale);
        if (cost < bestPlaceCost) {
          bestPlaceCost = cost;
          bestPlacePlan = directPlan;
        }
      }
    }

    // Step 9b: Fall back to vertical pre-place approach + shortcutting if direct transit collides
    if (!bestPlacePlan) {
      for (const dz of [0.12, 0.16, 0.08]) {
        const prePlacePos = [placeTcpPos[0], placeTcpPos[1], placeTcpPos[2] + dz];
        const pair = selectApproachAndTargetIK(tools, prePlacePos, placeTcpPos, placeYaw, curQ);
        if (!pair.ok) continue;
        const plan = planJointPath(tools, curQ, pair.approachJoints, env, { yaw: placeYaw });
        if (plan.ok) {
          const waypoints = shortcutPath(tools, [...plan.waypoints, pair.targetJoints]);
          const cost = estimatePathCost(waypoints, speedScale);
          if (cost < bestPlaceCost) {
            bestPlaceCost = cost;
            bestPlacePlan = { ok: true, waypoints };
          }
          break;
        }
      }
    }
  }

  if (!bestPlacePlan || !bestPlacePlan.ok) {
    return {
      ok: false,
      error: { code: 'PLACE_PLAN_FAILED', message: 'No collision-free place trajectory found.' },
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // Step 10: Execute the lowest-cost placement trajectory and release the module on Station B
  publishPathPreview(tools, [bestPlacePlan.waypoints]);
  moveRes = executeJointPath(tools, bestPlacePlan.waypoints, speedScale);
  if (!moveRes.ok) {
    return { ok: false, error: moveRes, missionStatus: tools.getMissionStatus().data };
  }

  const releaseRes = tools.openGripper();
  if (!releaseRes.ok) {
    return { ok: false, error: releaseRes, missionStatus: tools.getMissionStatus().data };
  }

  return {
    controller: 'atlas-optimized-planner-v2',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    missionStatus: tools.getMissionStatus().data,
  };
}

export default runMission;
