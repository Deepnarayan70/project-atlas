"""
PROJECT ATLAS — Level 2 Optimized Python Mission Controller

Isolated Level 2 controller (`mission_controller_v2.py`) preserving the frozen
Level 1 implementation (`mission_controller.py` / `motion_planner.py`).

Optimizations (all within documented ATLAS-6R physical & safety limits):
1. Uses full allowed speedScale = 1.0 for pre-checked transit, lift, and approach
   (REC-02 debunked the false 0.80 cap; maxSpeedScale = 1.0 in robot-model).
2. Sequential IK seeding (REC-03) and time/joint-continuity A* planning via
   `motion_planner_v2.py` (eliminates J4/J6 wrist flips in efficiency_corridor).
3. Uses pre-checked joint moves for short vertical descents/lifts where safe
   (avoids the 0.25/speedScale linear ramp overhead while keeping < 1 mm XY accuracy).
4. Compact approach clearances (0.07 m above module top, 0.09 m above destination)
   reducing vertical travel distance and duration.
5. Streamlined GRIPPER_SLIP_FAULT recovery (REC-06): on GRIPPER_SLIP_FAULT when
   already aligned, opens jaws, verifies open, and retries close_gripper() in
   place without wasting 2 extra retract/descend moves.
6. Completes cleanly immediately after verified release at Station B (skips
   redundant post-place retract move).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

CANDIDATE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CANDIDATE_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))
sys.path.insert(0, str(CANDIDATE_DIR / "strategies"))

from atlas_client import AtlasClient  # noqa: E402
from motion_planner_v2 import plan_joint_path  # noqa: E402


MAX_GRASP_ATTEMPTS = 4
TRANSIT_SPEED = 1.0
APPROACH_SPEED = 1.0
LIFT_SPEED = 1.0
MAX_SAFE_DROP_HEIGHT = 0.045


def _wrap_pi(angle: float) -> float:
    """Wrap an angle in radians to (-pi, pi]."""
    x = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if x <= -math.pi:
        x += 2.0 * math.pi
    return x


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _execute_joint_path(
    client: AtlasClient,
    joint_path: List[List[float]],
    speed_scale: float,
) -> None:
    """Publish TCP preview path and execute each verified joint-space segment."""
    if len(joint_path) <= 1:
        return

    tcp_waypoints = [
        client.compute_fk(q)["data"]["tcp"]["position"] for q in joint_path
    ]
    client.set_planned_path(tcp_waypoints)

    for idx, q_target in enumerate(joint_path[1:], start=1):
        res = client.move_joints(q_target, {"speedScale": speed_scale})
        if not res.get("ok"):
            raise RuntimeError(
                f"Segment {idx}/{len(joint_path) - 1} failed: "
                f"{res.get('code')} — {res.get('message')}"
            )


def _precheck_linear_segment(
    client: AtlasClient,
    start_joints: List[float],
    target_pose: Dict[str, Any],
    steps: int = 4,
) -> bool:
    """Pre-verify linear Cartesian interpolation via IK + swept collision checks."""
    p_start = client.compute_fk(start_joints)["data"]["tcp"]["position"]
    p_end = target_pose["position"]
    yaw = float(target_pose.get("yaw", 0.0))

    prev_q = list(start_joints)
    for k in range(1, steps + 1):
        u = k / steps
        p_interp = [
            p_start[0] + (p_end[0] - p_start[0]) * u,
            p_start[1] + (p_end[1] - p_start[1]) * u,
            p_start[2] + (p_end[2] - p_start[2]) * u,
        ]
        wp_pose = client.create_top_down_pose(p_interp, yaw)
        ik = client.solve_ik(wp_pose, {"seedJoints": prev_q})
        if not ik.get("ok"):
            return False
        next_q = ik["data"]["joints"]
        col = client.check_collision({"fromJoints": prev_q, "toJoints": next_q})
        if not col.get("ok") or col["data"]["colliding"]:
            return False
        prev_q = next_q
    return True


def _safe_move_short(
    client: AtlasClient,
    target_pose: Dict[str, Any],
    env: Dict[str, Any],
    robot_spec: Dict[str, Any],
    holding: bool,
    speed_scale: float,
    label: str,
) -> None:
    """
    Execute a short vertical approach/lift move using pre-checked joint space
    when swept-clear (eliminating linear ramp overhead while keeping exact endpoint),
    falling back to linear or full 3D obstacle planning if needed.
    """
    current_joints = client.get_joint_positions()["data"]
    ik = client.solve_ik(target_pose, {"seedJoints": current_joints})
    if ik.get("ok"):
        q_target = ik["data"]["joints"]
        swept = client.check_collision({"fromJoints": current_joints, "toJoints": q_target})
        if swept.get("ok") and not swept["data"]["colliding"]:
            res = client.move_joints(q_target, {"speedScale": speed_scale})
            if res.get("ok"):
                return

    if _precheck_linear_segment(client, current_joints, target_pose):
        res = client.move_to_pose(
            target_pose, {"mode": "linear", "speedScale": speed_scale}
        )
        if res.get("ok"):
            return

    ok, path, msg = plan_joint_path(
        client, current_joints, target_pose, env, robot_spec, holding=holding, speed_scale=speed_scale
    )
    if not ok:
        raise RuntimeError(f"Failed to plan {label}: {msg}")
    _execute_joint_path(client, path, speed_scale)


def _select_approach_pose(
    client: AtlasClient,
    obj_pos: List[float],
    obj_size: List[float],
    grasp_yaw: float,
    seed_joints: List[float],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Select a compact collision-free approach pose above the object that permits
    collision-free IK and vertical descent to the grasp pose.
    """
    grasp_pose = client.create_top_down_pose(obj_pos, grasp_yaw)
    for dz in (0.07, 0.10, 0.14):
        app_pos = [obj_pos[0], obj_pos[1], obj_pos[2] + obj_size[2] * 0.5 + dz]
        app_pose = client.create_top_down_pose(app_pos, grasp_yaw)
        ik = client.solve_ik(app_pose, {"seedJoints": seed_joints})
        if not ik.get("ok"):
            continue
        q_app = ik["data"]["joints"]
        col = client.check_collision(q_app)
        if col.get("ok") and not col["data"]["colliding"]:
            ik_g = client.solve_ik(grasp_pose, {"seedJoints": q_app})
            if ik_g.get("ok"):
                swept = client.check_collision({"fromJoints": q_app, "toJoints": ik_g["data"]["joints"]})
                if swept.get("ok") and not swept["data"]["colliding"]:
                    return app_pose, grasp_pose

    default_app = [obj_pos[0], obj_pos[1], obj_pos[2] + obj_size[2] * 0.5 + 0.09]
    return client.create_top_down_pose(default_app, grasp_yaw), grasp_pose


def _ensure_gripper_open(client: AtlasClient) -> None:
    """Open gripper if not already open and verify open state."""
    grip = client.inspect_gripper()["data"]
    if grip["state"] != "open" or grip["holdingObjectId"] is not None:
        res = client.open_gripper()
        if not res.get("ok"):
            raise RuntimeError(f"Failed to open gripper: {res.get('message')}")
        grip = client.inspect_gripper()["data"]
        if grip["state"] != "open":
            raise RuntimeError(f"Gripper failed to verify open state: {grip}")


def _pick_object_with_recovery(
    client: AtlasClient,
    target_id: str,
    env: Dict[str, Any],
    robot_spec: Dict[str, Any],
) -> Tuple[Dict[str, Any], float]:
    """
    Approach, descend, grasp, and verify holding `target_id` with streamlined
    bounded recovery for GRIPPER_SLIP_FAULT (per REC-06) and sensor uncertainty.
    """
    obj = client.get_object_pose(target_id)["data"]
    obj_pos = obj["position"]
    obj_size = obj["size"]
    grasp_yaw = _wrap_pi(float(obj.get("yaw", 0.0)))

    current_joints = client.get_joint_positions()["data"]
    approach_pose, grasp_pose = _select_approach_pose(
        client, obj_pos, obj_size, grasp_yaw, current_joints
    )

    ok, transit_path, plan_msg = plan_joint_path(
        client,
        current_joints,
        approach_pose,
        env,
        robot_spec,
        holding=False,
        speed_scale=TRANSIT_SPEED,
    )
    if not ok:
        raise RuntimeError(f"Could not plan path to pick approach: {plan_msg}")
    print(f"[v2:pick] {plan_msg}")
    _execute_joint_path(client, transit_path, TRANSIT_SPEED)

    _ensure_gripper_open(client)
    _safe_move_short(
        client,
        grasp_pose,
        env,
        robot_spec,
        holding=False,
        speed_scale=APPROACH_SPEED,
        label="pick descent",
    )

    for attempt in range(1, MAX_GRASP_ATTEMPTS + 1):
        close_res = client.close_gripper()
        grip = client.inspect_gripper()["data"]

        if close_res.get("ok") and grip.get("holdingObjectId") == target_id:
            print(
                f"[v2:grasp] Attempt #{attempt} succeeded: holding={grip['holdingObjectId']}, "
                f"quality={grip['graspQuality']}"
            )
            return approach_pose, grasp_yaw

        code = close_res.get("code", "UNKNOWN")
        print(f"[v2:grasp] Attempt #{attempt}/{MAX_GRASP_ATTEMPTS} failed ({code})")

        open_res = client.open_gripper()
        if not open_res.get("ok"):
            raise RuntimeError(f"Recovery open_gripper failed: {open_res.get('message')}")
        grip_after_open = client.inspect_gripper()["data"]
        if grip_after_open["state"] != "open" or grip_after_open["holdingObjectId"] is not None:
            raise RuntimeError(f"Gripper did not open cleanly during recovery: {grip_after_open}")

        # Per REC-06: on transient GRIPPER_SLIP_FAULT, TCP is already aligned inside
        # grasp envelope, so retrying close_gripper() in place avoids 2 extra moves.
        if code != "GRIPPER_SLIP_FAULT":
            _safe_move_short(
                client,
                approach_pose,
                env,
                robot_spec,
                holding=False,
                speed_scale=LIFT_SPEED,
                label="recovery retract",
            )
            obj = client.get_object_pose(target_id)["data"]
            obj_pos = obj["position"]
            grasp_yaw = _wrap_pi(float(obj.get("yaw", 0.0)))
            current_joints = client.get_joint_positions()["data"]
            approach_pose, grasp_pose = _select_approach_pose(
                client, obj_pos, obj_size, grasp_yaw, current_joints
            )
            _safe_move_short(
                client,
                grasp_pose,
                env,
                robot_spec,
                holding=False,
                speed_scale=APPROACH_SPEED,
                label="recovery re-descent",
            )

    raise RuntimeError(
        f"Failed to grasp {target_id} after {MAX_GRASP_ATTEMPTS} attempts."
    )


def _compute_release_targets(
    client: AtlasClient,
    target_id: str,
    dest: Dict[str, Any],
    grasp_yaw: float,
) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    """
    Compute compact safe approach and release poses above destination station,
    compensating for held-object TCP offset when uncertainty is inactive.
    """
    held_obj = client.get_object_pose(target_id)["data"]
    tcp_pos = client.get_end_effector_pose()["data"]["position"]

    obj_size = held_obj["size"]
    dest_pos = dest["position"]
    surface_z = float(dest.get("surfaceZ", dest_pos[2] - obj_size[2] * 0.5))
    resting_center_z = surface_z + obj_size[2] * 0.5
    target_obj_release_z = resting_center_z + 0.008

    off_x, off_y, off_z = 0.0, 0.0, 0.0
    if held_obj.get("held") and not held_obj.get("uncertainty", {}).get("enabled", False):
        off_x = _clamp(held_obj["position"][0] - tcp_pos[0], -0.025, 0.025)
        off_y = _clamp(held_obj["position"][1] - tcp_pos[1], -0.025, 0.025)
        off_z = _clamp(held_obj["position"][2] - tcp_pos[2], -0.015, 0.015)

    release_yaw = grasp_yaw
    if dest.get("yawTolerance") is not None:
        desired_yaw = float(dest.get("yaw") or 0.0)
        yaw_delta = _wrap_pi(desired_yaw - float(held_obj.get("yaw", grasp_yaw)))
        release_yaw = _wrap_pi(grasp_yaw + yaw_delta)

    release_tcp = [
        dest_pos[0] - off_x,
        dest_pos[1] - off_y,
        target_obj_release_z - off_z,
    ]
    approach_tcp = [
        release_tcp[0],
        release_tcp[1],
        resting_center_z + 0.09,
    ]

    dest_approach_pose = client.create_top_down_pose(approach_tcp, release_yaw)
    release_pose = client.create_top_down_pose(release_tcp, release_yaw)
    return dest_approach_pose, release_pose, resting_center_z


def run_mission(client: AtlasClient) -> None:
    """Execute the Level 2 efficiency-optimized pick-and-place mission."""
    robot_spec = client.get_robot_spec()
    env = client.scan_environment()["data"]
    dest = env["destination"]
    target_id = dest["targetObjectId"]

    _ensure_gripper_open(client)

    # 1. Pick with fault recovery
    pick_approach_pose, grasp_yaw = _pick_object_with_recovery(
        client, target_id, env, robot_spec
    )

    # 2. Lift cleanly above source fixture
    _safe_move_short(
        client,
        pick_approach_pose,
        env,
        robot_spec,
        holding=True,
        speed_scale=LIFT_SPEED,
        label="post-pick lift",
    )

    # 3. Re-read environment & plan time-optimal collision-free transport route
    env = client.scan_environment()["data"]
    dest = env["destination"]
    dest_approach_pose, release_pose, resting_center_z = _compute_release_targets(
        client, target_id, dest, grasp_yaw
    )

    current_joints = client.get_joint_positions()["data"]
    ok, carry_path, plan_msg = plan_joint_path(
        client,
        current_joints,
        dest_approach_pose,
        env,
        robot_spec,
        holding=True,
        speed_scale=TRANSIT_SPEED,
    )
    if not ok:
        raise RuntimeError(f"Could not plan transport path: {plan_msg}")
    print(f"[v2:transport] {plan_msg}")
    _execute_joint_path(client, carry_path, TRANSIT_SPEED)

    # 4. Descend safely to release pose above Station B
    _safe_move_short(
        client,
        release_pose,
        env,
        robot_spec,
        holding=True,
        speed_scale=APPROACH_SPEED,
        label="place descent",
    )

    # 5. Verify destination alignment and safe release height
    held_obj = client.get_object_pose(target_id)["data"]
    dxy = math.hypot(
        held_obj["position"][0] - dest["position"][0],
        held_obj["position"][1] - dest["position"][1],
    )
    drop_height = held_obj["position"][2] - resting_center_z
    if dxy > dest["tolerance"]:
        raise RuntimeError(f"Release XY error {dxy:.4f} m > tolerance {dest['tolerance']:.4f} m.")
    if drop_height > MAX_SAFE_DROP_HEIGHT:
        raise RuntimeError(f"Unsafe drop height {drop_height:.4f} m > {MAX_SAFE_DROP_HEIGHT:.4f} m.")

    # 6. Open gripper and verify release + mission completion
    open_res = client.open_gripper()
    if not open_res.get("ok"):
        raise RuntimeError(f"Release failed: {open_res.get('code')} — {open_res.get('message')}")

    grip_final = client.inspect_gripper()["data"]
    if grip_final["state"] != "open" or grip_final["holdingObjectId"] is not None:
        raise RuntimeError(f"Release verification failed: gripper={grip_final}")

    status = client.get_mission_status()["data"]
    print(
        f"[v2:done] Complete={status['success']} | simTime={status['metrics']['simTime']}s | "
        f"jointMove={status['metrics']['totalJointMovement']}rad | "
        f"path={status['metrics']['endEffectorPathLength']}m | cmds={status['metrics']['commandCount']}"
    )
    if not status["success"]:
        raise RuntimeError(f"Mission criteria not satisfied: {status['reason']}")


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
