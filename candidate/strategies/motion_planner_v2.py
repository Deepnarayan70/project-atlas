"""
PROJECT ATLAS — Level 2 Optimized 3D Geometric Motion Planner

Improvements over Level 1 (`motion_planner.py`, kept frozen):
1. Time-optimal + joint-continuity cost model: uses ATLAS-6R trapezoidal joint
   move duration (plus 0.15 s command overhead) and joint-movement penalty so A*
   minimizes actual simulated cycle time and avoids unnecessary wrist/shoulder flips.
2. Corridor-gap waypoint generation: detects vertical gaps between stacked
   obstacles (e.g., lower baffle + overhead duct) and generates mid-gap points.
3. Sequential IK branch continuity (REC-03): prevents picking an 8+ rad flipped
   direct branch when a clean 2-segment corridor route uses far less joint motion.
4. Greedy path shortcutting with duration-aware checking.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Tuple


Vec3 = List[float]
Joints = List[float]

MOVE_OVERHEAD_S = 0.15


def dist_3d(a: Vec3, b: Vec3) -> float:
    """Euclidean distance between two 3D points."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def dist_joints(q_a: Joints, q_b: Joints) -> float:
    """Weighted joint-space distance matching ATLAS-6R motor importance."""
    weights = (1.4, 1.2, 1.0, 0.7, 0.7, 0.5)
    return math.sqrt(sum(w * (a - b) ** 2 for w, a, b in zip(weights, q_a, q_b)))


def raw_joint_delta(q_a: Joints, q_b: Joints) -> float:
    """Sum of absolute motor angle deltas across all 6 joints (matches simulator metric)."""
    return sum(abs(a - b) for a, b in zip(q_a, q_b))


def joint_move_duration(
    q_a: Joints,
    q_b: Joints,
    robot_spec: Dict[str, Any],
    speed_scale: float = 1.0,
) -> float:
    """
    Exact synchronized trapezoidal joint-space duration from packages/robot-model/index.js
    plus per-command dispatch/settle overhead (0.15 s).
    """
    max_t = 0.0
    for i, spec in enumerate(robot_spec["joints"]):
        dq = abs(q_b[i] - q_a[i])
        if dq < 1e-9:
            continue
        v_max = spec["maxVelocity"] * speed_scale
        a_max = spec["maxAcceleration"] * speed_scale
        d_accel = (v_max * v_max) / a_max
        if dq <= d_accel:
            t = 2.0 * math.sqrt(dq / a_max)
        else:
            t = (dq / v_max) + (v_max / a_max)
        if t > max_t:
            max_t = t
    return max_t + MOVE_OVERHEAD_S


def point_in_workspace(pt: Vec3, workspace: Dict[str, float], margin: float = 0.05) -> bool:
    """Check whether a 3D TCP point lies comfortably inside workspace bounds."""
    return (
        workspace["xMin"] + margin <= pt[0] <= workspace["xMax"] - margin
        and workspace["yMin"] + margin <= pt[1] <= workspace["yMax"] - margin
        and max(workspace["zMin"] + 0.10, 0.10) <= pt[2] <= workspace["zMax"] - margin
    )


def point_within_reach(pt: Vec3, robot_spec: Dict[str, Any], margin: float = 0.02) -> bool:
    """Check whether a top-down TCP target's wrist center lies inside shoulder reach."""
    dims = robot_spec["dimensions"]
    d1 = dims["d1"]
    l2 = dims["L2"]
    l3 = dims["L3"]
    d_tool = dims["dTool"]

    wx, wy, wz = pt[0], pt[1], pt[2] + d_tool
    dist = math.sqrt(wx * wx + wy * wy + (wz - d1) ** 2)
    min_reach = abs(l2 - l3) + margin
    max_reach = l2 + l3 - margin
    return min_reach <= dist <= max_reach


def point_clears_obstacle(pt: Vec3, obs: Dict[str, Any], xy_margin: float, z_margin: float) -> bool:
    """Fast local geometry check to prune waypoints inside an expanded obstacle."""
    cx, cy, cz = obs["position"]
    if obs.get("type") == "cylinder":
        radius = obs["radius"]
        half_h = obs["height"] * 0.5
        if cz - half_h - z_margin <= pt[2] <= cz + half_h + z_margin:
            if math.hypot(pt[0] - cx, pt[1] - cy) < radius + xy_margin:
                return False
        return True

    sx, sy, sz = obs.get("size", [0.1, 0.1, 0.1])
    yaw = obs.get("yaw", 0.0)
    dx = pt[0] - cx
    dy = pt[1] - cy
    cos_y = math.cos(-yaw)
    sin_y = math.sin(-yaw)
    lx = dx * cos_y - dy * sin_y
    ly = dx * sin_y + dy * cos_y
    if (
        abs(lx) < sx * 0.5 + xy_margin
        and abs(ly) < sy * 0.5 + xy_margin
        and cz - sz * 0.5 - z_margin < pt[2] < cz + sz * 0.5 + z_margin
    ):
        return False
    return True


def point_clears_all_obstacles(
    pt: Vec3,
    obstacles: List[Dict[str, Any]],
    xy_margin: float = 0.07,
    z_margin: float = 0.04,
) -> bool:
    """Return True if point clears every obstacle with the given safety margins."""
    return all(point_clears_obstacle(pt, obs, xy_margin, z_margin) for obs in obstacles)


def _dedup_points(points: List[Vec3], min_sep: float = 0.05) -> List[Vec3]:
    """Deterministically deduplicate 3D waypoints preserving insertion order."""
    unique: List[Vec3] = []
    for pt in points:
        if all(dist_3d(pt, u) >= min_sep for u in unique):
            unique.append(pt)
    return unique


def _obstacle_z_span(obs: Dict[str, Any]) -> Tuple[float, float]:
    """Return (z_min, z_max) of a box or cylinder obstacle."""
    cz = obs["position"][2]
    h = obs["height"] if obs.get("type") == "cylinder" else obs.get("size", [0.1, 0.1, 0.1])[2]
    return cz - 0.5 * h, cz + 0.5 * h


def generate_candidate_waypoints(
    p_start: Vec3,
    p_goal: Vec3,
    env: Dict[str, Any],
    robot_spec: Dict[str, Any],
    holding: bool = False,
) -> List[Vec3]:
    """
    Generate deterministic candidate 3D waypoints around all obstacles, including
    vertical corridor gaps between stacked obstacles, overhead/lateral clearances,
    and chord midpoint offsets.
    """
    workspace = env["workspace"]
    obstacles = env.get("obstacles", [])

    clear_xy = 0.13 if holding else 0.10
    clear_z = 0.08 if holding else 0.05
    z_max_allowed = workspace["zMax"] - 0.06

    z_mid = max(0.20, min(0.50, 0.5 * (p_start[2] + p_goal[2]) + 0.08))
    z_low = max(0.20, min(p_start[2], p_goal[2]))
    z_high = 0.52

    raw_points: List[Vec3] = []

    # 1. Vertical corridor gaps between pairs of obstacles (e.g., lower baffle + overhead duct)
    for i in range(len(obstacles)):
        z1_min, z1_max = _obstacle_z_span(obstacles[i])
        for j in range(i + 1, len(obstacles)):
            z2_min, z2_max = _obstacle_z_span(obstacles[j])
            low_top, high_bot = (z1_max, z2_min) if z1_max < z2_min else (z2_max, z1_min)
            if high_bot - low_top >= 0.22:
                # Mid-corridor height leaves clearance above lower obstacle and below upper duct
                gap_z = max(low_top + clear_z + 0.02, 0.5 * (low_top + high_bot) - 0.06)
                cx = 0.5 * (obstacles[i]["position"][0] + obstacles[j]["position"][0])
                cy = 0.5 * (obstacles[i]["position"][1] + obstacles[j]["position"][1])
                raw_points.append([cx, cy, gap_z])
                raw_points.append([0.5 * (p_start[0] + p_goal[0]), 0.5 * (p_start[1] + p_goal[1]), gap_z])

    # 2. Obstacle-aware clearance points (overhead + lateral + corners)
    for obs in obstacles:
        cx, cy, cz = obs["position"]
        if obs.get("type") == "cylinder":
            obs_h = obs["height"]
            z_top = cz + obs_h * 0.5 + clear_z
            if z_top <= z_max_allowed:
                raw_points.append([cx, cy, z_top])

            z_levels = sorted({round(z, 3) for z in (z_low, z_mid, min(z_high, z_max_allowed))})
            for r_pad in (clear_xy, clear_xy + 0.07):
                rad = obs["radius"] + r_pad
                for k in range(8):
                    ang = k * (math.pi / 4.0)
                    px = cx + rad * math.cos(ang)
                    py = cy + rad * math.sin(ang)
                    for z in z_levels:
                        raw_points.append([px, py, z])
        else:
            sx, sy, sz = obs.get("size", [0.1, 0.1, 0.1])
            yaw = obs.get("yaw", 0.0)
            z_top = cz + sz * 0.5 + clear_z
            if z_top <= z_max_allowed:
                raw_points.append([cx, cy, z_top])

            z_levels = sorted({round(z, 3) for z in (z_low, z_mid, min(z_high, z_max_allowed))})
            cos_y = math.cos(yaw)
            sin_y = math.sin(yaw)
            hx = sx * 0.5
            hy = sy * 0.5
            for pad in (clear_xy, clear_xy + 0.06):
                local_offsets = [
                    (hx + pad, 0.0),
                    (-(hx + pad), 0.0),
                    (0.0, hy + pad),
                    (0.0, -(hy + pad)),
                    (hx + pad, hy + pad),
                    (hx + pad, -(hy + pad)),
                    (-(hx + pad), hy + pad),
                    (-(hx + pad), -(hy + pad)),
                ]
                for lx, ly in local_offsets:
                    wx = cx + lx * cos_y - ly * sin_y
                    wy = cy + lx * sin_y + ly * cos_y
                    for z in z_levels:
                        raw_points.append([wx, wy, z])

    # 3. Midpoint & perpendicular corridor waypoints between start and goal
    mx = 0.5 * (p_start[0] + p_goal[0])
    my = 0.5 * (p_start[1] + p_goal[1])
    for z in (0.34, 0.44, 0.54):
        raw_points.append([mx, my, z])

    dx = p_goal[0] - p_start[0]
    dy = p_goal[1] - p_start[1]
    chord = math.hypot(dx, dy)
    if chord > 1e-4:
        nx, ny = -dy / chord, dx / chord
        for offset in (-0.24, -0.14, 0.14, 0.24):
            for z in (0.28, 0.42, 0.56):
                raw_points.append([mx + offset * nx, my + offset * ny, z])

    # 4. Safe central hub points
    raw_points.extend([
        [0.36, 0.0, 0.52],
        [0.32, 0.0, 0.40],
    ])

    xy_filter = 0.08 if holding else 0.06
    z_filter = 0.05 if holding else 0.03
    filtered = [
        pt for pt in raw_points
        if point_in_workspace(pt, workspace)
        and point_within_reach(pt, robot_spec)
        and point_clears_all_obstacles(pt, obstacles, xy_margin=xy_filter, z_margin=z_filter)
    ]
    return _dedup_points(filtered, min_sep=0.05)


def generate_dense_fallback_waypoints(
    env: Dict[str, Any],
    robot_spec: Dict[str, Any],
    holding: bool = False,
) -> List[Vec3]:
    """Deterministic cylindrical workspace grid used only if primary roadmap fails."""
    workspace = env["workspace"]
    obstacles = env.get("obstacles", [])
    xy_filter = 0.08 if holding else 0.06
    z_filter = 0.05 if holding else 0.03

    points: List[Vec3] = []
    radii = (0.24, 0.36, 0.48, 0.60)
    angles_deg = (-135, -90, -45, 0, 45, 90, 135)
    heights = (0.24, 0.38, 0.52, 0.66, 0.80)

    for z in heights:
        for r in radii:
            for deg in angles_deg:
                rad = math.radians(deg)
                pt = [r * math.cos(rad), r * math.sin(rad), z]
                if (
                    point_in_workspace(pt, workspace)
                    and point_within_reach(pt, robot_spec)
                    and point_clears_all_obstacles(pt, obstacles, xy_margin=xy_filter, z_margin=z_filter)
                ):
                    points.append(pt)
    return _dedup_points(points, min_sep=0.06)


def _edge_cost(
    p_a: Vec3,
    q_a: Joints,
    p_b: Vec3,
    q_b: Joints,
    robot_spec: Dict[str, Any],
    speed_scale: float,
) -> float:
    """
    Time- and joint-continuity cost: actual simulated segment duration (with 0.15s overhead)
    plus small joint-delta and TCP-length tie-breakers to avoid wrist flips.
    """
    dur = joint_move_duration(q_a, q_b, robot_spec, speed_scale)
    return dur + 0.05 * raw_joint_delta(q_a, q_b) + 0.10 * dist_3d(p_a, p_b)


def _solve_node_branches(
    client: Any,
    pt: Vec3,
    yaw: float,
    seed_joints: Joints,
    safety_margin: float,
    max_branches: int = 2,
) -> List[Joints]:
    """Solve IK for a 3D top-down pose using sequential seedJoints (REC-03)."""
    pose = client.create_top_down_pose(pt, yaw)
    ik = client.solve_ik(pose, {"seedJoints": seed_joints})
    if not ik.get("ok"):
        return []

    valid: List[Joints] = []
    for sol in ik["data"].get("allSolutions", [])[:max_branches]:
        q = sol["joints"]
        col = client.check_collision(q, {"safetyMargin": safety_margin})
        if col.get("ok") and not col["data"]["colliding"]:
            valid.append(q)
    return valid


def _shortcut_path(
    client: Any,
    path: List[Joints],
    safety_margin: float,
    robot_spec: Dict[str, Any],
    speed_scale: float,
) -> List[Joints]:
    """Greedily skip intermediate waypoints when direct swept move is safe and not a flip."""
    if len(path) <= 2:
        return path

    smoothed: List[Joints] = [path[0]]
    i = 0
    last = len(path) - 1
    while i < last:
        next_idx = i + 1
        for j in range(last, i + 1, -1):
            # Keep shortcut only if it also doesn't worsen joint motion vs multi-hop
            multi_dq = sum(raw_joint_delta(path[k], path[k + 1]) for k in range(i, j))
            direct_dq = raw_joint_delta(path[i], path[j])
            if direct_dq > multi_dq + 0.5:
                continue
            col = client.check_collision(
                {"fromJoints": path[i], "toJoints": path[j]},
                {"safetyMargin": safety_margin},
            )
            if col.get("ok") and not col["data"]["colliding"]:
                next_idx = j
                break
        smoothed.append(path[next_idx])
        i = next_idx
    return smoothed


def _lazy_astar_search(
    client: Any,
    start_joints: Joints,
    p_start: Vec3,
    goal_nodes: List[Tuple[Joints, Vec3]],
    waypoint_nodes: List[Tuple[Joints, Vec3]],
    safety_margin: float,
    robot_spec: Dict[str, Any],
    speed_scale: float,
    max_neighbors: int = 12,
) -> Optional[List[Joints]]:
    """
    Deterministic Lazy A* minimizing simulated cycle time and joint delta.
    Swept collision checks are deferred until an edge is popped from the heap.
    """
    p_goal = goal_nodes[0][1]

    nodes: List[Tuple[Joints, Vec3, bool]] = [(start_joints, p_start, False)]
    for q_g, p_g in goal_nodes:
        nodes.append((q_g, p_g, True))
    for q_w, p_w in waypoint_nodes:
        nodes.append((q_w, p_w, False))

    n_total = len(nodes)
    goal_indices = [idx for idx in range(1, 1 + len(goal_nodes))]

    pq: List[Tuple[float, float, int, int, int]] = []
    tie_counter = 0
    heapq.heappush(pq, (0.10 * dist_3d(p_start, p_goal), 0.0, tie_counter, 0, -1))

    g_best: Dict[int, float] = {}
    parent: Dict[int, int] = {}
    checked_edges: Dict[Tuple[int, int], bool] = {}

    while pq:
        _, g_cur, _, u, p_idx = heapq.heappop(pq)
        if u in g_best and g_best[u] <= g_cur:
            continue

        if p_idx != -1:
            edge_key = (p_idx, u)
            if edge_key not in checked_edges:
                q_prev = nodes[p_idx][0]
                q_curr = nodes[u][0]
                col = client.check_collision(
                    {"fromJoints": q_prev, "toJoints": q_curr},
                    {"safetyMargin": safety_margin},
                )
                checked_edges[edge_key] = bool(col.get("ok") and not col["data"]["colliding"])
            if not checked_edges[edge_key]:
                continue

        g_best[u] = g_cur
        parent[u] = p_idx

        if nodes[u][2]:
            rev_path: List[Joints] = []
            cur = u
            while cur != -1:
                rev_path.append(nodes[cur][0])
                cur = parent[cur]
            rev_path.reverse()
            return rev_path

        q_u, p_u, _ = nodes[u]
        candidates: List[Tuple[float, float, int]] = []
        for v in range(1, n_total):
            if v == u:
                continue
            q_v, p_v, is_goal_v = nodes[v]
            step_cost = _edge_cost(p_u, q_u, p_v, q_v, robot_spec, speed_scale)
            new_g = g_cur + step_cost
            if v in g_best and g_best[v] <= new_g:
                continue
            # Admissible time lower bound based on remaining distance / joint motion
            h_v = 0.0 if is_goal_v else 0.10 * dist_3d(p_v, p_goal)
            candidates.append((new_g + h_v, new_g, v))

        candidates.sort(key=lambda item: (item[0], item[2]))

        pushed_goals = set()
        pushed_count = 0
        for f_v, new_g, v in candidates:
            if v in goal_indices:
                tie_counter += 1
                heapq.heappush(pq, (f_v, new_g, tie_counter, v, u))
                pushed_goals.add(v)
            elif pushed_count < max_neighbors:
                tie_counter += 1
                heapq.heappush(pq, (f_v, new_g, tie_counter, v, u))
                pushed_count += 1

        for g_idx in goal_indices:
            if g_idx not in pushed_goals and g_idx != u:
                q_v, p_v, _ = nodes[g_idx]
                new_g = g_cur + _edge_cost(p_u, q_u, p_v, q_v, robot_spec, speed_scale)
                if g_idx not in g_best or new_g < g_best[g_idx]:
                    tie_counter += 1
                    heapq.heappush(pq, (new_g, new_g, tie_counter, g_idx, u))

    return None


def plan_joint_path(
    client: Any,
    start_joints: Joints,
    goal_pose: Dict[str, Any],
    env: Dict[str, Any],
    robot_spec: Dict[str, Any],
    holding: bool = False,
    speed_scale: float = 1.0,
) -> Tuple[bool, List[Joints], str]:
    """
    Plan an efficient, collision-free joint-space trajectory from `start_joints`
    to `goal_pose`, avoiding wrist-flip branches (REC-03) and minimizing simulated time.
    """
    p_start = client.compute_fk(start_joints)["data"]["tcp"]["position"]
    p_goal = list(goal_pose["position"])
    goal_yaw = float(goal_pose.get("yaw", 0.0))

    ik_goal = client.solve_ik(goal_pose, {"seedJoints": start_joints})
    if not ik_goal.get("ok"):
        return False, [], f"Goal IK failed: {ik_goal.get('message', ik_goal.get('code'))}"

    all_goal_sols = [sol["joints"] for sol in ik_goal["data"].get("allSolutions", [])]

    for margin in (0.004, 0.0):
        goal_nodes: List[Tuple[Joints, Vec3]] = []
        for q_g in all_goal_sols:
            col = client.check_collision(q_g, {"safetyMargin": margin})
            if col.get("ok") and not col["data"]["colliding"]:
                goal_nodes.append((q_g, p_goal))

        if not goal_nodes:
            continue

        # 1. Direct swept check ONLY for non-flipped branches (within +1.2 rad of nearest branch)
        min_goal_dq = min(raw_joint_delta(start_joints, q_g) for q_g, _ in goal_nodes)
        for q_g, _ in goal_nodes:
            if raw_joint_delta(start_joints, q_g) > min_goal_dq + 1.2:
                continue
            swept = client.check_collision(
                {"fromJoints": start_joints, "toJoints": q_g},
                {"safetyMargin": margin},
            )
            if swept.get("ok") and not swept["data"]["colliding"]:
                return True, [start_joints, q_g], "Direct swept path is collision-free."

        # 2. Primary obstacle/corridor roadmap + time-optimal Lazy A*
        wp_points = generate_candidate_waypoints(p_start, p_goal, env, robot_spec, holding=holding)
        wp_nodes: List[Tuple[Joints, Vec3]] = []
        for pt in wp_points:
            for q_w in _solve_node_branches(client, pt, goal_yaw, start_joints, margin, max_branches=2):
                wp_nodes.append((q_w, pt))

        path = _lazy_astar_search(
            client, start_joints, p_start, goal_nodes, wp_nodes, margin, robot_spec, speed_scale
        )
        if path:
            smoothed = _shortcut_path(client, path, margin, robot_spec, speed_scale)
            return True, smoothed, f"Planned {len(smoothed) - 1}-segment optimized path (margin={margin:.3f}m)."

        # 3. Deterministic dense cylindrical fallback grid
        fallback_points = generate_dense_fallback_waypoints(env, robot_spec, holding=holding)
        fb_nodes = list(wp_nodes)
        for pt in fallback_points:
            if any(dist_3d(pt, existing_pt) < 0.05 for _, existing_pt in fb_nodes):
                continue
            for q_w in _solve_node_branches(client, pt, goal_yaw, start_joints, margin, max_branches=1):
                fb_nodes.append((q_w, pt))

        path = _lazy_astar_search(
            client, start_joints, p_start, goal_nodes, fb_nodes, margin, robot_spec, speed_scale, max_neighbors=16
        )
        if path:
            smoothed = _shortcut_path(client, path, margin, robot_spec, speed_scale)
            return True, smoothed, f"Planned {len(smoothed) - 1}-segment fallback grid path (margin={margin:.3f}m)."

    return False, [], "No collision-free path found to goal pose."
