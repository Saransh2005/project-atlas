/**
 * Deterministic 3D Motion Planner & Cycle-Time Optimizer for ATLAS-6R.
 *
 * Pure ES module (no Node-only fs/path imports) so it runs identically in both
 * the headless CLI and the browser 3D dashboard.
 */

// Step 1: ATLAS-6R physical joint limits, velocity/acceleration caps, and per-move dispatch overhead
const JOINT_LIMITS = [
  [-2.9671, 2.9671],
  [-1.7453, 2.0944],
  [-2.2689, 2.0944],
  [-3.1416, 3.1416],
  [-2.0944, 2.0944],
  [-3.1416, 3.1416],
];

const JOINT_MAX_VEL = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0];
const JOINT_MAX_ACC = [5.5, 5.0, 6.0, 8.0, 8.0, 10.0];
const MOVE_OVERHEAD = 0.15;

function createSeededRng(seed = 1337) {
  let a = (seed >>> 0) || 1;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function jointDistance(a, b) {
  let sum = 0;
  for (let i = 0; i < 6; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

/**
 * Exact synchronized trapezoidal/triangular joint-space move duration + 0.15s overhead,
 * matching packages/robot-model/index.js `computeJointMoveDuration`.
 */
export function computeExactMoveDuration(a, b, speedScale = 1.0) {
  let maxTime = 0;
  for (let i = 0; i < 6; i++) {
    const dq = Math.abs(b[i] - a[i]);
    if (dq < 1e-9) continue;
    const vMax = JOINT_MAX_VEL[i] * speedScale;
    const aMax = JOINT_MAX_ACC[i] * speedScale;
    const dAccel = (vMax * vMax) / aMax;
    const t = dq <= dAccel ? 2 * Math.sqrt(dq / aMax) : dq / vMax + vMax / aMax;
    if (t > maxTime) maxTime = t;
  }
  return maxTime + MOVE_OVERHEAD;
}

/**
 * Combined cycle-time + joint-travel tie-breaker objective.
 */
export function estimateMoveCost(a, b, speedScale = 1.0) {
  let l1 = 0;
  for (let i = 0; i < 6; i++) l1 += Math.abs(b[i] - a[i]);
  return computeExactMoveDuration(a, b, speedScale) + 0.005 * l1;
}

export function estimatePathCost(waypoints, speedScale = 1.0) {
  let cost = 0;
  for (let i = 1; i < waypoints.length; i++) {
    cost += estimateMoveCost(waypoints[i - 1], waypoints[i], speedScale);
  }
  return cost;
}
// Step 2: Swept-collision helpers wrapping tools.checkCollision for segments and single postures
export function isSegmentFree(tools, fromJoints, toJoints, safetyMargin = 0) {
  const res = tools.checkCollision({ fromJoints, toJoints }, { safetyMargin });
  return Boolean(res.ok && !res.data.colliding);
}

export function isConfigFree(tools, joints, safetyMargin = 0) {
  const res = tools.checkCollision(joints, { safetyMargin });
  return Boolean(res.ok && !res.data.colliding);
}
/**
 * Select the fastest collision-free IK branch for a Cartesian target pose.
 */
// Step 3: Evaluate all IK branches across candidate yaws and return the lowest-cost collision-free posture
export function selectBestTargetIK(tools, targetPos, yawCandidates, seedJoints) {
  let best = null;
  let bestCost = Infinity;

  for (const yaw of yawCandidates) {
    const pose = tools.createTopDownPose(targetPos, yaw);
    const ik = tools.solveIK(pose, { seedJoints });
    if (!ik.ok) continue;

    for (const sol of ik.data.allSolutions) {
      if (!isConfigFree(tools, sol.joints, 0)) continue;
      const cost = estimateMoveCost(seedJoints, sol.joints);
      if (cost < bestCost) {
        bestCost = cost;
        best = { joints: sol.joints, yaw, cost };
      }
    }
  }

  if (!best) {
    return {
      ok: false,
      code: 'NO_COLLISION_FREE_IK',
      message: `No collision-free IK branch for target [${targetPos.join(', ')}]`,
    };
  }
  return { ok: true, ...best };
}

/**
 * Select a collision-free (approachQ, targetQ) pair from all IK branches.
 */
export function selectApproachAndTargetIK(tools, approachPos, targetPos, yaw, seedJoints, safetyMargin = 0.002) {
  const targetPose = tools.createTopDownPose(targetPos, yaw);
  const ikTarget = tools.solveIK(targetPose, { seedJoints });
  if (!ikTarget.ok) {
    return { ok: false, code: ikTarget.code, message: ikTarget.message };
  }

  let best = null;
  let bestScore = Infinity;

  for (const sol of ikTarget.data.allSolutions) {
    const tJoints = sol.joints;
    if (!isConfigFree(tools, tJoints, 0)) continue;

    const appPose = tools.createTopDownPose(approachPos, yaw);
    const ikApp = tools.solveIK(appPose, { seedJoints: tJoints });
    if (!ikApp.ok) continue;

    for (const appSol of ikApp.data.allSolutions) {
      const aJoints = appSol.joints;
      if (!isConfigFree(tools, aJoints, safetyMargin)) continue;
      if (!isSegmentFree(tools, aJoints, tJoints, 0)) continue;

      const score = estimateMoveCost(seedJoints, aJoints) + estimateMoveCost(aJoints, tJoints);
      if (score < bestScore) {
        bestScore = score;
        best = { approachJoints: aJoints, targetJoints: tJoints, score };
      }
      break;
    }
  }

  if (!best) {
    for (const sol of ikTarget.data.allSolutions) {
      const tJoints = sol.joints;
      if (!isConfigFree(tools, tJoints, 0)) continue;
      const appPose = tools.createTopDownPose(approachPos, yaw);
      const ikApp = tools.solveIK(appPose, { seedJoints: tJoints });
      if (!ikApp.ok) continue;
      for (const appSol of ikApp.data.allSolutions) {
        const aJoints = appSol.joints;
        if (isConfigFree(tools, aJoints, 0) && isSegmentFree(tools, aJoints, tJoints, 0)) {
          return { ok: true, approachJoints: aJoints, targetJoints: tJoints };
        }
      }
    }
    return {
      ok: false,
      code: 'NO_COLLISION_FREE_IK',
      message: `No collision-free IK branch for target [${targetPos.join(', ')}]`,
    };
  }

  return { ok: true, approachJoints: best.approachJoints, targetJoints: best.targetJoints };
}

// Step 4: Extract obstacle bounding cylinders/heights from env.obstacles for dynamic via-point generation
function summarizeObstacles(env) {
  let maxTopZ = 0;
  const items = [];
  for (const obs of env.obstacles || []) {
    if (obs.type === 'cylinder') {
      const topZ = obs.position[2] + obs.height * 0.5;
      const botZ = obs.position[2] - obs.height * 0.5;
      maxTopZ = Math.max(maxTopZ, topZ);
      items.push({
        x: obs.position[0],
        y: obs.position[1],
        rx: obs.radius,
        ry: obs.radius,
        botZ,
        topZ,
      });
    } else {
      const sx = obs.size?.[0] ?? 0.1;
      const sy = obs.size?.[1] ?? 0.1;
      const sz = obs.size?.[2] ?? 0.1;
      const topZ = obs.position[2] + sz * 0.5;
      const botZ = obs.position[2] - sz * 0.5;
      maxTopZ = Math.max(maxTopZ, topZ);
      const rXY = 0.5 * Math.hypot(sx, sy);
      items.push({
        x: obs.position[0],
        y: obs.position[1],
        rx: rXY,
        ry: rXY,
        botZ,
        topZ,
      });
    }
  }
  return { maxTopZ, items };
}

function buildCandidateViaJoints(tools, startQ, goalQ, env, yaw) {
  const startFk = tools.computeFK(startQ).data;
  const goalFk = tools.computeFK(goalQ).data;
  const pA = startFk.tcp.position;
  const pB = goalFk.tcp.position;

  const { maxTopZ, items } = summarizeObstacles(env);
  const zMax = Math.min(env.workspace?.zMax ?? 1.15, 0.96);

  const candidatePoses = [];
  const midX = 0.5 * (pA[0] + pB[0]);
  const midY = 0.5 * (pA[1] + pB[1]);

  // 1. Tight-and-safe overhead clearances plus corridor mid-gaps between stacked obstacles
  const zLevels = new Set([
    Math.min(zMax, Math.max(pA[2], pB[2]) + 0.14),
    Math.min(zMax, Math.max(pA[2], pB[2]) + 0.22),
  ]);
  for (const obs of items) {
    if (obs.topZ + 0.09 <= zMax) zLevels.add(obs.topZ + 0.09);
    if (obs.topZ + 0.14 <= zMax) zLevels.add(obs.topZ + 0.14);
    if (obs.topZ + 0.22 <= zMax) zLevels.add(obs.topZ + 0.22);
    // Check mid-gaps between lower obstacles and overhead ducts
    for (const obs2 of items) {
      if (obs2.botZ > obs.topZ + 0.16) {
        zLevels.add(0.5 * (obs.topZ + obs2.botZ));
        zLevels.add(obs.topZ + 0.10);
      }
    }
  }
  if (maxTopZ > 0 && maxTopZ + 0.16 <= zMax) {
    zLevels.add(maxTopZ + 0.16);
  }

  for (const z of zLevels) {
    if (z > 0.12 && z <= zMax) {
      candidatePoses.push([midX, midY, z]);
      candidatePoses.push([midX - 0.08, midY, z]);
      candidatePoses.push([midX + 0.08, midY, z]);
      candidatePoses.push([pA[0], pA[1], z]);
      candidatePoses.push([pB[0], pB[1], z]);
    }
  }

  // 2. Polar / radial detours around the robot base at multiple angles and radii
  const angA = Math.atan2(pA[1], pA[0]);
  const angB = Math.atan2(pB[1], pB[0]);
  let midAng = Math.atan2(
    Math.sin(angA) + Math.sin(angB),
    Math.cos(angA) + Math.cos(angB)
  );
  if (Math.hypot(Math.sin(angA) + Math.sin(angB), Math.cos(angA) + Math.cos(angB)) < 1e-3) {
    midAng = angA + Math.PI * 0.5;
  }

  const radii = [0.24, 0.34, 0.44, 0.56, 0.66];
  const detourZs = [0.24, 0.36, 0.48, 0.62];
  const angles = [midAng, midAng + 0.4, midAng - 0.4, 0, Math.PI * 0.5, -Math.PI * 0.5];

  for (const r of radii) {
    for (const ang of angles) {
      for (const z of detourZs) {
        candidatePoses.push([r * Math.cos(ang), r * Math.sin(ang), z]);
      }
    }
  }

  // 3. Obstacle-relative tight lateral/outer detours
  for (const obs of items) {
    const zMid = Math.min(zMax, Math.max(0.24, obs.topZ * 0.5));
    for (const margin of [0.11, 0.16]) {
      candidatePoses.push([obs.x + obs.rx + margin, obs.y, zMid]);
      candidatePoses.push([obs.x - obs.rx - margin, obs.y, zMid]);
      candidatePoses.push([obs.x, obs.y + obs.ry + margin, zMid]);
      candidatePoses.push([obs.x, obs.y - obs.ry - margin, zMid]);
      candidatePoses.push([obs.x + obs.rx + margin, obs.y, Math.min(zMax, obs.topZ + 0.14)]);
    }
  }

  // Step 5: Combine joint-space mid-postures and deduplicated Cartesian via-points solved via IK
  const viaJoints = [];
  const seen = new Set();

  // 5a. Joint-space mid-postures seeded between startQ and goalQ
  const midJ1 = 0.5 * (startQ[0] + goalQ[0]);
  const midJoints = startQ.map((v, i) => 0.5 * (v + goalQ[i]));
  const jointSeeds = [
    midJoints,
    [midJ1, midJoints[1] - 0.35, midJoints[2] + 0.15, midJoints[3], midJoints[4] + 0.2, midJoints[5]],
    [midJ1, -0.35, -0.25, 0, Math.PI / 2 + 0.6, 0],
    [midJ1, -0.60, 0.45, 0, Math.PI / 2 + 0.15, 0],
    [startQ[0], startQ[1] - 0.25, startQ[2] + 0.1, startQ[3], startQ[4] + 0.15, startQ[5]],
    [goalQ[0], goalQ[1] - 0.25, goalQ[2] + 0.1, goalQ[3], goalQ[4] + 0.15, goalQ[5]],
  ];
  for (const q of jointSeeds) {
    if (isConfigFree(tools, q, 0)) {
      viaJoints.push(q);
    }
  }

  // 5b. Solve top-down IK for each unique Cartesian candidate and keep collision-free branches
  const seedMid = midJoints;
  for (const pos of candidatePoses) {
    const key = `${pos[0].toFixed(2)},${pos[1].toFixed(2)},${pos[2].toFixed(2)}`;
    if (seen.has(key)) continue;
    seen.add(key);

    const ik = tools.solveIK(tools.createTopDownPose(pos, yaw), { seedJoints: seedMid });
    if (!ik.ok) continue;
    for (const sol of ik.data.allSolutions.slice(0, 2)) {
      if (isConfigFree(tools, sol.joints, 0)) {
        viaJoints.push(sol.joints);
      }
    }
  }

  return viaJoints;
}

// Step 6: Deterministic seeded 6D joint-space RRT-Connect fallback for cluttered obstacle layouts
function rrtConnectPlan(tools, startQ, goalQ, options = {}) {
  const maxIters = options.maxIters ?? 500;
  const stepSize = options.stepSize ?? 0.35;
  const rng = createSeededRng(options.seed ?? 1337);

  const treeA = [{ q: [...startQ], parent: -1 }];
  const treeB = [{ q: [...goalQ], parent: -1 }];

  function nearestIndex(tree, target) {
    let bestIdx = 0;
    let bestD = Infinity;
    for (let i = 0; i < tree.length; i++) {
      const d = jointDistance(tree[i].q, target);
      if (d < bestD) {
        bestD = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  function steer(fromQ, toQ, maxStep) {
    const d = jointDistance(fromQ, toQ);
    if (d <= maxStep) return [...toQ];
    const ratio = maxStep / d;
    return fromQ.map((v, i) => v + (toQ[i] - v) * ratio);
  }

  function extend(tree, targetQ) {
    const idx = nearestIndex(tree, targetQ);
    const qNear = tree[idx].q;
    const qNew = steer(qNear, targetQ, stepSize);
    if (!isConfigFree(tools, qNew, 0)) return { status: 'trapped', idx };
    if (!isSegmentFree(tools, qNear, qNew, 0)) return { status: 'trapped', idx };
    const newIdx = tree.length;
    tree.push({ q: qNew, parent: idx });
    if (jointDistance(qNew, targetQ) < 1e-4) {
      return { status: 'reached', idx: newIdx };
    }
    return { status: 'advanced', idx: newIdx };
  }

  function connect(tree, targetQ) {
    let safety = 0;
    while (safety++ < 30) {
      const res = extend(tree, targetQ);
      if (res.status !== 'advanced') return res;
    }
    return { status: 'trapped', idx: tree.length - 1 };
  }

  function extractPath(tree, idx) {
    const path = [];
    let cur = idx;
    while (cur !== -1) {
      path.push(tree[cur].q);
      cur = tree[cur].parent;
    }
    path.reverse();
    return path;
  }

  // Alternate growing treeA and treeB toward random/biased samples until both trees connect
  for (let iter = 0; iter < maxIters; iter++) {
    const qRand = new Array(6);
    if (iter % 7 === 0) {
      for (let i = 0; i < 6; i++) {
        qRand[i] = 0.5 * (startQ[i] + goalQ[i]) + (rng() - 0.5) * 1.2;
        qRand[i] = Math.max(JOINT_LIMITS[i][0], Math.min(JOINT_LIMITS[i][1], qRand[i]));
      }
    } else {
      for (let i = 0; i < 6; i++) {
        const [lo, hi] = JOINT_LIMITS[i];
        qRand[i] = lo + rng() * (hi - lo);
      }
    }

    const fromA = iter % 2 === 0;
    const t1 = fromA ? treeA : treeB;
    const t2 = fromA ? treeB : treeA;

    const ext = extend(t1, qRand);
    if (ext.status !== 'trapped') {
      const qTarget = t1[ext.idx].q;
      const con = connect(t2, qTarget);
      if (con.status === 'reached') {
        const path1 = extractPath(t1, ext.idx);
        const path2 = extractPath(t2, con.idx).reverse();
        const combined = fromA ? [...path1, ...path2.slice(1)] : [...path2.reverse(), ...path1.slice(1)];
        const ordered = jointDistance(combined[0], startQ) < 1e-4 ? combined : combined.reverse();
        return shortcutPath(tools, ordered);
      }
    }
  }

  return null;
}

// Step 7: Greedy path shortcutting to skip redundant intermediate waypoints when direct segments are collision-free
export function shortcutPath(tools, waypoints) {
  if (waypoints.length <= 2) return waypoints;
  const result = [waypoints[0]];
  let i = 0;
  while (i < waypoints.length - 1) {
    let farthest = i + 1;
    for (let j = waypoints.length - 1; j > i + 1; j--) {
      if (isSegmentFree(tools, waypoints[i], waypoints[j], 0)) {
        farthest = j;
        break;
      }
    }
    result.push(waypoints[farthest]);
    i = farthest;
  }
  return result;
}

/**
 * Plan the fastest collision-free joint-space trajectory from startQ to goalQ.
 */
export function planJointPath(tools, startQ, goalQ, env, options = {}) {
  if (jointDistance(startQ, goalQ) < 1e-5) {
    return { ok: true, waypoints: [startQ] };
  }

  // Stage 1: Direct segment check (fastest possible: 1 move command, 0 intermediate stops)
  if (isSegmentFree(tools, startQ, goalQ, 0)) {
    return { ok: true, waypoints: [startQ, goalQ] };
  }

  const yaw = options.yaw ?? 0;
  const viaList = buildCandidateViaJoints(tools, startQ, goalQ, env, yaw);

  // Stage 2: Best 1-via path (2 move commands) evaluated by exact trapezoidal duration cost
  let bestPath = null;
  let bestCost = Infinity;

  const validFromStart = [];
  const validToGoal = [];

  for (const v of viaList) {
    const okA = isSegmentFree(tools, startQ, v, 0);
    const okB = isSegmentFree(tools, v, goalQ, 0);
    if (okA && okB) {
      const path = [startQ, v, goalQ];
      const cost = estimatePathCost(path);
      if (cost < bestCost) {
        bestCost = cost;
        bestPath = path;
      }
    }
    if (okA) validFromStart.push(v);
    if (okB) validToGoal.push(v);
  }

  if (bestPath) {
    return { ok: true, waypoints: bestPath };
  }

  // Stage 3: Best 2-via path (3 move commands) using branch-and-bound cost pruning
  validFromStart.sort((a, b) => estimateMoveCost(startQ, a) - estimateMoveCost(startQ, b));
  validToGoal.sort((a, b) => estimateMoveCost(a, goalQ) - estimateMoveCost(b, goalQ));

  const limitA = Math.min(validFromStart.length, 36);
  const limitB = Math.min(validToGoal.length, 36);

  for (let i = 0; i < limitA; i++) {
    const v1 = validFromStart[i];
    const c1 = estimateMoveCost(startQ, v1);
    if (c1 >= bestCost) continue;
    for (let j = 0; j < limitB; j++) {
      const v2 = validToGoal[j];
      const lowerBound = c1 + estimateMoveCost(v1, v2) + estimateMoveCost(v2, goalQ);
      if (lowerBound >= bestCost) continue;
      if (isSegmentFree(tools, v1, v2, 0)) {
        bestCost = lowerBound;
        bestPath = [startQ, v1, v2, goalQ];
      }
    }
  }

  if (bestPath) {
    return { ok: true, waypoints: bestPath };
  }

  // Stage 4: Deterministic RRT-Connect fallback when 1-via and 2-via detours are blocked
  const rrtPath = rrtConnectPlan(tools, startQ, goalQ, { maxIters: 600, seed: 1337 });
  if (rrtPath) {
    return { ok: true, waypoints: rrtPath };
  }

  return {
    ok: false,
    code: 'PLANNING_FAILED',
    message: 'Could not find a collision-free joint-space trajectory.',
  };
}
