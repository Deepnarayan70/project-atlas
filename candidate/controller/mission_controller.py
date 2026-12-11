"""
PROJECT ATLAS — Level 1 Python Mission Controller

Dynamic, deterministic, fault-resilient pick-and-place mission controller for ATLAS-6R.
Reads objects, destination, platforms, and obstacles dynamically from the simulator,
plans collision-free 3D trajectories around obstacles, verifies grasps, recovers from
GRIPPER_SLIP_FAULT, handles bounded sensor uncertainty, and releases safely.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Allow importing SDK client and candidate strategy modules
CANDIDATE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CANDIDATE_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))
sys.path.insert(0, str(CANDIDATE_DIR / "strategies"))

from atlas_client import AtlasClient  # noqa: E402
from motion_planner import plan_joint_path  # noqa: E402


MAX_GRASP_ATTEMPTS = 4
TRANSIT_SPEED = 0.85
APPROACH_SPEED = 0.50
LIFT_SPEED = 0.60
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


def _safe_move_cartesian(
    client: AtlasClient,
    target_pose: Dict[str, Any],
    env: Dict[str, Any],
    robot_spec: Dict[str, Any],
    holding: bool,
    speed_scale: float,
    label: str,
) -> None:
    """
    Move to a nearby Cartesian pose using pre-checked linear motion when safe,
    falling back to the full 3D joint-space obstacle planner if linear is blocked.
    """
    current_joints = client.get_joint_positions()["data"]
    if _precheck_linear_segment(client, current_joints, target_pose):
        res = client.move_to_pose(
            target_pose, {"mode": "linear", "speedScale": speed_scale}
        )
        if res.get("ok"):
            return
        print(f"[controller] Linear {label} fallback ({res.get('code')}): {res.get('message')}")

    ok, path, msg = plan_joint_path(
        client, current_joints, target_pose, env, robot_spec, holding=holding
    )
    if not ok:
        raise RuntimeError(f"Failed to plan {label}: {msg}")
    _execute_joint_path(client, path, speed_scale)


def _select_approach_pose(
    client: AtlasClient,
    obj_pos: List[float],
    obj_size: List[float],
    grasp_yaw: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Choose a valid approach pose above the object that permits collision-free
    IK and a collision-free vertical descent to the grasp pose.
    """
    grasp_pose = client.create_top_down_pose(obj_pos, grasp_yaw)
    for dz in (0.12, 0.09, 0.16):
        app_pos = [obj_pos[0], obj_pos[1], obj_pos[2] + obj_size[2] * 0.5 + dz]
        app_pose = client.create_top_down_pose(app_pos, grasp_yaw)
        ik = client.solve_ik(app_pose)
        if not ik.get("ok"):
            continue
        q_app = ik["data"]["joints"]
        col = client.check_collision(q_app)
        if col.get("ok") and not col["data"]["colliding"]:
            if _precheck_linear_segment(client, q_app, grasp_pose):
                return app_pose, grasp_pose

    # Default fallback height if pre-check is constrained
    default_app = [obj_pos[0], obj_pos[1], obj_pos[2] + obj_size[2] * 0.5 + 0.12]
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
    Approach, descend, grasp, and verify holding `target_id` with bounded
    recovery for GRIPPER_SLIP_FAULT and bounded sensor uncertainty.
    Returns `(approach_pose, grasp_yaw)`.
    """
    obj = client.get_object_pose(target_id)["data"]
    obj_pos = obj["position"]
    obj_size = obj["size"]
    grasp_yaw = _wrap_pi(float(obj.get("yaw", 0.0)))

    print(
        f"[perception] Target {target_id} measured at "
        f"{[round(v, 4) for v in obj_pos]}, yaw={grasp_yaw:.4f} rad, "
        f"noise_enabled={obj['uncertainty']['enabled']}"
    )

    approach_pose, grasp_pose = _select_approach_pose(
        client, obj_pos, obj_size, grasp_yaw
    )

    current_joints = client.get_joint_positions()["data"]
    ok, transit_path, plan_msg = plan_joint_path(
        client, current_joints, approach_pose, env, robot_spec, holding=False
    )
    if not ok:
        raise RuntimeError(f"Could not plan path to pick approach: {plan_msg}")
    print(f"[plan:pick] {plan_msg}")
    _execute_joint_path(client, transit_path, TRANSIT_SPEED)

    for attempt in range(1, MAX_GRASP_ATTEMPTS + 1):
        _ensure_gripper_open(client)

        _safe_move_cartesian(
            client,
            grasp_pose,
            env,
            robot_spec,
            holding=False,
            speed_scale=APPROACH_SPEED,
            label="pick descent",
        )

        close_res = client.close_gripper()
        grip = client.inspect_gripper()["data"]

        if close_res.get("ok") and grip.get("holdingObjectId") == target_id:
            print(
                f"[grasp] Attempt #{attempt} succeeded: holding={grip['holdingObjectId']}, "
                f"quality={grip['graspQuality']}"
            )
            return approach_pose, grasp_yaw

        code = close_res.get("code", "UNKNOWN")
        print(
            f"[grasp] Attempt #{attempt}/{MAX_GRASP_ATTEMPTS} failed "
            f"({code}): {close_res.get('message', '')} | gripper={grip}"
        )

        # Explicit fault recovery: open gripper, verify open, re-establish approach
        open_res = client.open_gripper()
        if not open_res.get("ok"):
            raise RuntimeError(f"Recovery open_gripper failed: {open_res.get('message')}")
        grip_after_open = client.inspect_gripper()["data"]
        if grip_after_open["state"] != "open" or grip_after_open["holdingObjectId"] is not None:
            raise RuntimeError(f"Gripper did not open cleanly during recovery: {grip_after_open}")
        print("[recovery] Gripper verified open; re-establishing grasp approach.")

        # Lift back to safe approach height before re-attempting grasp
        _safe_move_cartesian(
            client,
            approach_pose,
            env,
            robot_spec,
            holding=False,
            speed_scale=LIFT_SPEED,
            label="recovery retract",
        )

        # Re-read object pose without adding arbitrary XY bias
        obj = client.get_object_pose(target_id)["data"]
        obj_pos = obj["position"]
        grasp_yaw = _wrap_pi(float(obj.get("yaw", 0.0)))
        approach_pose, grasp_pose = _select_approach_pose(
            client, obj_pos, obj_size, grasp_yaw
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
    Compute safe approach and release poses above destination station, accounting
    for carried-object offset once securely held inside the gripper.
    """
    held_obj = client.get_object_pose(target_id)["data"]
    tcp_pos = client.get_end_effector_pose()["data"]["position"]

    obj_size = held_obj["size"]
    dest_pos = dest["position"]
    surface_z = float(dest.get("surfaceZ", dest_pos[2] - obj_size[2] * 0.5))
    resting_center_z = surface_z + obj_size[2] * 0.5

    # Release 8 mm above resting center (well within 45 mm safe drop limit)
    target_obj_release_z = resting_center_z + 0.008

    # When held, uncertainty.enabled is False so we know the rigid offset between TCP and object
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
        resting_center_z + 0.16,
    ]

    dest_approach_pose = client.create_top_down_pose(approach_tcp, release_yaw)
    release_pose = client.create_top_down_pose(release_tcp, release_yaw)
    return dest_approach_pose, release_pose, resting_center_z


def run_mission(client: AtlasClient) -> None:
    """Execute the complete autonomous pick-and-place mission."""
    robot_spec = client.get_robot_spec()
    env = client.scan_environment()["data"]
    state = client.get_robot_state()["data"]
    dest = env["destination"]
    target_id = dest["targetObjectId"]

    print(
        f"[mission] Scenario={env['scenarioId']} | Seed={env['seed']} | "
        f"Obstacles={len(env['obstacles'])} | InitialTCP={[round(v, 3) for v in state['endEffectorPose']['position']]}"
    )

    _ensure_gripper_open(client)

    # 1. Perceive, approach, pick, and recover from any transient slip fault
    pick_approach_pose, grasp_yaw = _pick_object_with_recovery(
        client, target_id, env, robot_spec
    )

    # 2. Lift safely while carrying the module
    _safe_move_cartesian(
        client,
        pick_approach_pose,
        env,
        robot_spec,
        holding=True,
        speed_scale=LIFT_SPEED,
        label="post-pick lift",
    )

    # 3. Re-read environment & plan collision-free transport route to Station B
    env = client.scan_environment()["data"]
    dest = env["destination"]
    dest_approach_pose, release_pose, resting_center_z = _compute_release_targets(
        client, target_id, dest, grasp_yaw
    )

    current_joints = client.get_joint_positions()["data"]
    ok, carry_path, plan_msg = plan_joint_path(
        client, current_joints, dest_approach_pose, env, robot_spec, holding=True
    )
    if not ok:
        raise RuntimeError(f"Could not plan collision-free transport path: {plan_msg}")
    print(f"[plan:transport] {plan_msg}")
    _execute_joint_path(client, carry_path, TRANSIT_SPEED)

    # 4. Descend to safe release height above Station B
    _safe_move_cartesian(
        client,
        release_pose,
        env,
        robot_spec,
        holding=True,
        speed_scale=APPROACH_SPEED,
        label="place descent",
    )

    # 5. Verify destination alignment and safe release height before opening gripper
    held_obj = client.get_object_pose(target_id)["data"]
    dxy = math.hypot(
        held_obj["position"][0] - dest["position"][0],
        held_obj["position"][1] - dest["position"][1],
    )
    drop_height = held_obj["position"][2] - resting_center_z
    print(
        f"[place-check] dXY={dxy * 1000:.2f}mm (tol {dest['tolerance'] * 1000:.1f}mm) | "
        f"dropHeight={drop_height * 1000:.2f}mm (max {MAX_SAFE_DROP_HEIGHT * 1000:.0f}mm)"
    )
    if dxy > dest["tolerance"]:
        raise RuntimeError(f"Release XY alignment error {dxy:.4f} m exceeds tolerance {dest['tolerance']:.4f} m.")
    if drop_height > MAX_SAFE_DROP_HEIGHT:
        raise RuntimeError(f"Unsafe release height {drop_height:.4f} m > {MAX_SAFE_DROP_HEIGHT:.4f} m.")

    # 6. Open gripper, verify release, and retract cleanly
    open_res = client.open_gripper()
    if not open_res.get("ok"):
        raise RuntimeError(f"Release failed: {open_res.get('code')} — {open_res.get('message')}")

    grip_final = client.inspect_gripper()["data"]
    if grip_final["state"] != "open" or grip_final["holdingObjectId"] is not None:
        raise RuntimeError(f"Release verification failed: gripper={grip_final}")

    _safe_move_cartesian(
        client,
        dest_approach_pose,
        env,
        robot_spec,
        holding=False,
        speed_scale=LIFT_SPEED,
        label="post-place retract",
    )

    # 7. Verify mission completion
    status = client.get_mission_status()["data"]
    print(
        f"[mission] Complete={status['success']} | Reason={status['reason']} | "
        f"simTime={status['metrics']['simTime']}s | "
        f"collisions={status['metrics']['collisionCount']} | "
        f"violations={status['metrics']['constraintViolationCount']}"
    )
    if not status["success"]:
        raise RuntimeError(f"Mission criteria not satisfied: {status['reason']}")


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
