"""
Deterministic 3D Geometric Motion Planner for ATLAS-6R.

Implements:
1. Dynamic obstacle-aware 3D waypoint generation (overhead + lateral + corridor).
2. Local workspace, kinematic reach, and geometric pre-filtering.
3. Exact simulator IK and swept collision checking (`solve_ik`, `check_collision`).
4. Lazy A* graph search over valid IK configurations with deterministic tie-breaking.
5. Greedy path shortcutting to eliminate redundant waypoints.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Tuple


Vec3 = List[float]
Joints = List[float]


def dist_3d(a: Vec3, b: Vec3) -> float:
    """Euclidean distance between two 3D points."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def dist_joints(q_a: Joints, q_b: Joints) -> float:
    """Weighted joint-space distance matching ATLAS-6R motor importance."""
    weights = (1.4, 1.2, 1.0, 0.7, 0.7, 0.5)
    return math.sqrt(sum(w * (a - b) ** 2 for w, a, b in zip(weights, q_a, q_b)))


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

    # For top-down TCP [0, 0, -1], wrist center sits dTool directly above TCP.
    wx, wy, wz = pt[0], pt[1], pt[2] + d_tool
    dist = math.sqrt(wx * wx + wy * wy + (wz - d1) ** 2)
    min_reach = abs(l2 - l3) + margin
    max_reach = l2 + l3 - margin
    return min_reach <= dist <= max_reach


def point_clears_obstacle(pt: Vec3, obs: Dict[str, Any], xy_margin: float, z_margin: float) -> bool:
    """Fast local geometry check to prune waypoints obviously inside an expanded obstacle."""
    cx, cy, cz = obs["position"]
    if obs.get("type") == "cylinder":
        radius = obs["radius"]
        half_h = obs["height"] * 0.5
        if cz - half_h - z_margin <= pt[2] <= cz + half_h + z_margin:
            if math.hypot(pt[0] - cx, pt[1] - cy) < radius + xy_margin:
                return False
        return True

    # Oriented bounding box rotated by yaw around world Z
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
    xy_margin: float = 0.08,
    z_margin: float = 0.05,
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


def generate_candidate_waypoints(
    p_start: Vec3,
    p_goal: Vec3,
    env: Dict[str, Any],
    robot_spec: Dict[str, Any],
    holding: bool = False,
) -> List[Vec3]:
    """
    Generate deterministic candidate 3D waypoints around all environment obstacles,
    along with corridor, lateral, and hub waypoints, then filter for workspace,
    kinematic reach, and obstacle clearance.
    """
    workspace = env["workspace"]
    obstacles = env.get("obstacles", [])

    clear_xy = 0.14 if holding else 0.11
    clear_z = 0.09 if holding else 0.05
    z_max_allowed = workspace["zMax"] - 0.06

    z_mid = max(0.24, min(0.55, 0.5 * (p_start[2] + p_goal[2]) + 0.08))
    z_low = max(0.22, min(p_start[2], p_goal[2]))
    z_high = 0.56

    raw_points: List[Vec3] = []

    # 1. Obstacle-aware clearance points (overhead + lateral + corners)
    for obs in obstacles:
        cx, cy, cz = obs["position"]
        if obs.get("type") == "cylinder":
            obs_h = obs["height"]
            z_top = cz + obs_h * 0.5 + clear_z
            if z_top <= z_max_allowed:
                raw_points.append([cx, cy, z_top])
                if z_top + 0.08 <= z_max_allowed:
                    raw_points.append([cx, cy, z_top + 0.08])

            z_levels = sorted({round(z, 3) for z in (z_low, z_mid, min(z_high, z_max_allowed))})
            for r_pad in (clear_xy, clear_xy + 0.08):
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
                if z_top + 0.08 <= z_max_allowed:
                    raw_points.append([cx, cy, z_top + 0.08])

            z_levels = sorted({round(z, 3) for z in (z_low, z_mid, min(z_high, z_max_allowed))})
            cos_y = math.cos(yaw)
            sin_y = math.sin(yaw)
            hx = sx * 0.5
            hy = sy * 0.5
            for pad in (clear_xy, clear_xy + 0.07):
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

    # 2. Midpoint & perpendicular corridor waypoints between start and goal
    mx = 0.5 * (p_start[0] + p_goal[0])
    my = 0.5 * (p_start[1] + p_goal[1])
    for z in (0.30, 0.44, 0.56, 0.68):
        raw_points.append([mx, my, z])

    dx = p_goal[0] - p_start[0]
    dy = p_goal[1] - p_start[1]
    chord = math.hypot(dx, dy)
    if chord > 1e-4:
        nx, ny = -dy / chord, dx / chord
        for offset in (-0.28, -0.16, 0.16, 0.28):
            for z in (0.30, 0.46, 0.62):
                raw_points.append([mx + offset * nx, my + offset * ny, z])

    # 3. Safe central hub points (useful when crossing around base or tall obstacles)
    raw_points.extend([
        [0.36, 0.0, 0.56],
        [0.32, 0.0, 0.42],
        [0.40, 0.0, 0.70],
    ])

    # Filter for workspace, reachability, and local obstacle clearance
    xy_filter = 0.09 if holding else 0.07
    z_filter = 0.05 if holding else 0.03
    filtered = [
        pt for pt in raw_points
        if point_in_workspace(pt, workspace)
        and point_within_reach(pt, robot_spec)
        and point_clears_all_obstacles(pt, obstacles, xy_margin=xy_filter, z_margin=z_filter)
    ]
    return _dedup_points(filtered, min_sep=0.055)


def generate_dense_fallback_waypoints(
    env: Dict[str, Any],
    robot_spec: Dict[str, Any],
    holding: bool = False,
) -> List[Vec3]:
    """Deterministic cylindrical workspace grid used only if primary roadmap fails."""
    workspace = env["workspace"]
    obstacles = env.get("obstacles", [])
    xy_filter = 0.09 if holding else 0.07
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


def _edge_cost(p_a: Vec3, q_a: Joints, p_b: Vec3, q_b: Joints) -> float:
    """Combined TCP travel + weighted joint-space cost for path selection."""
    return dist_3d(p_a, p_b) + 0.15 * dist_joints(q_a, q_b)


def _solve_node_branches(
    client: Any,
    pt: Vec3,
    yaw: float,
    seed_joints: Joints,
    safety_margin: float,
    max_branches: int = 2,
) -> List[Joints]:
    """Solve IK for a 3D top-down pose and return collision-free joint branches."""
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
) -> List[Joints]:
    """Greedily skip intermediate waypoints whenever a direct swept move is collision-free."""
    if len(path) <= 2:
        return path

    smoothed: List[Joints] = [path[0]]
    i = 0
    last = len(path) - 1
    while i < last:
        next_idx = i + 1
        for j in range(last, i + 1, -1):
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
    max_neighbors: int = 12,
) -> Optional[List[Joints]]:
    """
    Run deterministic Lazy A* over joint/TCP nodes.
    Swept collision checks are deferred until an edge is popped from the priority queue.
    """
    p_goal = goal_nodes[0][1]

    # Node table: index 0 = start, 1..G = goal_nodes, G+1.. = waypoint_nodes
    nodes: List[Tuple[Joints, Vec3, bool]] = [(start_joints, p_start, False)]
    for q_g, p_g in goal_nodes:
        nodes.append((q_g, p_g, True))
    for q_w, p_w in waypoint_nodes:
        nodes.append((q_w, p_w, False))

    n_total = len(nodes)
    goal_indices = [idx for idx in range(1, 1 + len(goal_nodes))]

    # Priority queue entries: (f_score, g_score, tie_idx, node_idx, parent_idx)
    pq: List[Tuple[float, float, int, int, int]] = []
    tie_counter = 0
    heapq.heappush(pq, (dist_3d(p_start, p_goal), 0.0, tie_counter, 0, -1))

    g_best: Dict[int, float] = {}
    parent: Dict[int, int] = {}
    checked_edges: Dict[Tuple[int, int], bool] = {}

    while pq:
        _, g_cur, _, u, p_idx = heapq.heappop(pq)
        if u in g_best and g_best[u] <= g_cur:
            continue

        # Verify swept edge (p_idx -> u) lazily before accepting u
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

        if nodes[u][2]:  # Reached a goal node
            rev_path: List[Joints] = []
            cur = u
            while cur != -1:
                rev_path.append(nodes[cur][0])
                cur = parent[cur]
            rev_path.reverse()
            return rev_path

        q_u, p_u, _ = nodes[u]
        # Rank candidate neighbors deterministically by edge + heuristic cost
        candidates: List[Tuple[float, float, int]] = []
        for v in range(1, n_total):
            if v == u:
                continue
            q_v, p_v, is_goal_v = nodes[v]
            step_cost = _edge_cost(p_u, q_u, p_v, q_v)
            new_g = g_cur + step_cost
            if v in g_best and g_best[v] <= new_g:
                continue
            h_v = 0.0 if is_goal_v else dist_3d(p_v, p_goal)
            candidates.append((new_g + h_v, new_g, v))

        candidates.sort(key=lambda item: (item[0], item[2]))

        # Always keep goal nodes eligible, plus top max_neighbors closest waypoints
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
                new_g = g_cur + _edge_cost(p_u, q_u, p_v, q_v)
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
) -> Tuple[bool, List[Joints], str]:
    """
    Plan a collision-free joint-space trajectory from `start_joints` to `goal_pose`.

    Returns `(ok, joint_path, message)` where `joint_path` starts with `start_joints`
    and ends at a valid IK branch of `goal_pose`.
    """
    p_start = client.compute_fk(start_joints)["data"]["tcp"]["position"]
    p_goal = list(goal_pose["position"])
    goal_yaw = float(goal_pose.get("yaw", 0.0))

    ik_goal = client.solve_ik(goal_pose, {"seedJoints": start_joints})
    if not ik_goal.get("ok"):
        return False, [], f"Goal IK failed: {ik_goal.get('message', ik_goal.get('code'))}"

    all_goal_sols = [sol["joints"] for sol in ik_goal["data"].get("allSolutions", [])]

    # Try safe margin first, then exact margin (0.0) if corridor is tight
    for margin in (0.004, 0.0):
        goal_nodes: List[Tuple[Joints, Vec3]] = []
        for q_g in all_goal_sols:
            col = client.check_collision(q_g, {"safetyMargin": margin})
            if col.get("ok") and not col["data"]["colliding"]:
                goal_nodes.append((q_g, p_goal))

        if not goal_nodes:
            continue

        # 1. Direct swept check first (fast path for unobstructed moves)
        for q_g, _ in goal_nodes:
            swept = client.check_collision(
                {"fromJoints": start_joints, "toJoints": q_g},
                {"safetyMargin": margin},
            )
            if swept.get("ok") and not swept["data"]["colliding"]:
                return True, [start_joints, q_g], "Direct swept path is collision-free."

        # 2. Primary obstacle-aware roadmap + Lazy A*
        wp_points = generate_candidate_waypoints(p_start, p_goal, env, robot_spec, holding=holding)
        wp_nodes: List[Tuple[Joints, Vec3]] = []
        for pt in wp_points:
            for q_w in _solve_node_branches(client, pt, goal_yaw, start_joints, margin, max_branches=2):
                wp_nodes.append((q_w, pt))

        path = _lazy_astar_search(client, start_joints, p_start, goal_nodes, wp_nodes, margin)
        if path:
            smoothed = _shortcut_path(client, path, margin)
            return True, smoothed, f"Planned {len(smoothed) - 1}-segment obstacle-aware path (margin={margin:.3f}m)."

        # 3. Deterministic dense cylindrical fallback grid
        fallback_points = generate_dense_fallback_waypoints(env, robot_spec, holding=holding)
        fb_nodes = list(wp_nodes)
        for pt in fallback_points:
            if any(dist_3d(pt, existing_pt) < 0.05 for _, existing_pt in fb_nodes):
                continue
            for q_w in _solve_node_branches(client, pt, goal_yaw, start_joints, margin, max_branches=1):
                fb_nodes.append((q_w, pt))

        path = _lazy_astar_search(client, start_joints, p_start, goal_nodes, fb_nodes, margin, max_neighbors=16)
        if path:
            smoothed = _shortcut_path(client, path, margin)
            return True, smoothed, f"Planned {len(smoothed) - 1}-segment fallback grid path (margin={margin:.3f}m)."

    return False, [], "No collision-free path found to goal pose."
