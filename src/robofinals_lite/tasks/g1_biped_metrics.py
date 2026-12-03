"""Acceptance metrics from measured free-base and foot states (SI units)."""

import numpy as np


def capture_biped_states(env, times):
    """Read each batched sensor once; return per-world diagnostic SI states.

    These privileged audit values never enter the actor or WBC observations.
    """
    from scipy.spatial.transform import Rotation

    from robofinals_lite.compat import as_torch

    def array(value):
        return as_torch(value).detach().cpu().numpy().copy()

    robot = env.scene["robot"]
    action = env.action_manager.get_term("wbc")
    feet = [robot.body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
    bodies = array(robot.data.body_link_pose_w)
    roots = array(robot.data.root_link_pose_w)
    # This pinned Isaac Lab profile uses XYZW throughout.
    values = {
        "root": roots,
        "rpy_rad": Rotation.from_quat(roots[:, 3:7]).as_euler("xyz"),
        "velocity": array(robot.data.root_link_vel_w),
        "body_angular_velocity": array(robot.data.root_link_ang_vel_b),
        "feet": bodies[:, feet],
        "foot_forces": array(env.scene["feet_contact"].data.net_forces_w),
        "joints": array(robot.data.joint_pos),
        "command": array(action.raw_actions)[:, :3],
        "effective_navigation_command": action.homie.cmd.copy(),
        "applied_torque": array(robot.data.applied_torque),
        "tool": array(env.scene["tool"].data.root_link_pose_w),
        "palm": bodies[:, robot.body_names.index("right_arm_link_7")],
        "screw": array(env.scene["screw"].data.root_link_pose_w),
    }
    contact_names = None
    if "tool_hand_contact" in env.scene.sensors:
        sensor = env.scene["tool_hand_contact"]
        names = getattr(sensor, "sensor_names", None)
        contact_names = list(names if names is not None else sensor.body_names)
        values["tool_hand_normal_forces_w"] = array(sensor.data.force_matrix_w)
        values["right_hand_net_contact_forces_w"] = array(sensor.data.net_forces_w)
    heading = action.heading_hold
    estimates = array(heading.heading)
    rows = []
    for i in range(env.num_envs):
        row = {key: value[i].tolist() for key, value in values.items()}
        row["time_s"] = float(times[i])
        row["homie_policy_mode"] = action.homie.policy_modes[i]
        row["imu_heading_audit"] = {
            "estimated_relative_yaw_rad": float(estimates[i]),
            "reference_relative_yaw_rad": float(heading.reference[i]),
            "active": bool(heading.active[i]),
            "sample_count": int(heading.samples[i]),
            "sample_dt_s": heading.sample_dt,
        }
        if contact_names is not None:
            row["tool_hand_contact_names"] = contact_names
        rows.append(row)
    return rows


def capture_biped_state(env, time_s):
    """Single-world convenience for offline audits."""
    if env.num_envs != 1:
        raise ValueError("Use capture_biped_states for batched worlds")
    return capture_biped_states(env, [time_s])[0]


def grip_point_in_palm(row):
    from scipy.spatial.transform import Rotation

    tool, palm = np.array(row["tool"]), np.array(row["palm"])
    world = Rotation.from_quat(tool[3:7]).apply([0.165, -0.1425, 0]) + tool[:3]
    return Rotation.from_quat(palm[3:7]).inv().apply(world - palm[:3])


def grip_rotation_drift_deg(samples):
    """Rotation of the tool relative to the hand, measured from the first row."""
    from scipy.spatial.transform import Rotation

    palm = Rotation.from_quat(np.array([r["palm"][3:7] for r in samples]))
    tool = Rotation.from_quat(np.array([r["tool"][3:7] for r in samples]))
    relative = palm.inv() * tool
    return np.degrees((relative[0].inv() * relative).magnitude())


def minimum_sole_height(samples):
    """Lowest G1 contact-sphere surface over the level z=0 walking area.

    This asset has four 5 mm spheres per ankle-roll link. An ankle origin can
    remain above the floor while its rotated toe spheres tunnel through it.
    """
    from scipy.spatial.transform import Rotation

    feet = np.array([row["feet"] for row in samples])
    if feet.shape[-1] != 7:
        return None
    centers = np.array(
        [[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03], [0.12, 0.03, -0.03], [0.12, -0.03, -0.03]]
    )
    rotations = (
        Rotation.from_quat(feet[..., 3:7].reshape(-1, 4)).as_matrix().reshape(*feet.shape[:2], 3, 3)
    )
    world = np.einsum("...ij,kj->...ki", rotations, centers) + feet[..., None, :3]
    return float(world[..., 2].min() - 0.005)


def validate_biped(samples, scenario, *, require_tool=False):
    if len(samples) < 2:
        return {"passed": False, "reason": "insufficient measured samples"}
    t = np.array([r["time_s"] for r in samples])
    p = np.array([r["root"][:3] for r in samples])
    rpy = np.array([r["rpy_rad"] for r in samples])
    v = np.array([r["velocity"] for r in samples])
    feet = np.array([r["feet"] for r in samples])
    force = np.array([r["foot_forces"] for r in samples])
    steady = (t >= 2) & (t <= 5)
    if not steady.any():
        return {"passed": False, "reason": "missing standing settle period"}
    tilt = np.linalg.norm(rpy[:, :2], axis=1)
    sole_height = minimum_sole_height(samples)
    checks = {
        "finite": bool(all(np.isfinite(x).all() for x in [t, p, rpy, v, feet, force])),
        "upright": bool(p[:, 2].min() > 0.60 and tilt.max() < 0.35),
        "stand_speed": bool(np.linalg.norm(v[steady, :2], axis=1).mean() < 0.10),
        "stand_drift": bool(np.linalg.norm(p[steady][-1, :2] - p[steady][0, :2]) < 0.15),
        "weight_supported_by_feet": bool(force[steady, :, 2].sum(axis=1).mean() > 350),
        "feet_do_not_tunnel_through_floor": sole_height is not None and sole_height > -0.01,
    }
    metrics = {
        "min_pelvis_height_m": float(p[:, 2].min()),
        "max_tilt_rad": float(tilt.max()),
        "stand_mean_speed_m_s": float(np.linalg.norm(v[steady, :2], axis=1).mean()),
        "stand_mean_vertical_force_N": float(force[steady, :, 2].sum(axis=1).mean()),
        "minimum_sole_height_m": sole_height,
    }
    if scenario == "walk-turn-stop":
        walk = (t >= 5.02) & (t <= 13)
        turn = (t >= 18.02) & (t <= 23)
        stop1 = (t >= 16) & (t <= 18)
        stop2 = t >= 26
        checks["all_phases_recorded"] = bool(
            all(x.any() for x in [walk, turn, stop1, stop2]) and t[-1] >= 28
        )
        if checks["all_phases_recorded"]:
            heading = np.unwrap(rpy[:, 2])
            distance = float(np.linalg.norm(p[walk][-1, :2] - p[walk][0, :2]))
            yaw = float(heading[turn][-1] - heading[turn][0])
            walk_heading_drift = float(np.max(np.abs(heading[walk] - heading[walk][0])))
            displacement = p[walk][-1, :2] - p[walk][0, :2]
            forward = np.array([np.cos(heading[walk][0]), np.sin(heading[walk][0])])
            cross_track = float(abs(displacement @ np.array([-forward[1], forward[0]])))
            lift = np.ptp(feet[walk, :, 2], axis=0)
            stance = force[walk, :, 2] > 30
            single_support = [int(np.sum(stance[:, i] & ~stance[:, 1 - i])) for i in (0, 1)]
            checks.update(
                walk_distance=distance > 0.6,
                walk_straight=walk_heading_drift < 0.2 and cross_track < 0.15,
                turn_angle=0.8 < yaw < 2.2,
                both_feet_lift=bool(np.all(lift > 0.02)),
                alternating_support=bool(min(single_support) > 5),
            )
            metrics.update(
                walk_distance_m=distance,
                walk_heading_drift_rad=walk_heading_drift,
                walk_cross_track_m=cross_track,
                turn_angle_rad=yaw,
                foot_lift_range_m=lift.tolist(),
                single_support_samples=single_support,
            )
            for name, mask in [("stop_after_walk", stop1), ("stop_after_turn", stop2)]:
                speed = float(np.linalg.norm(v[mask, :2], axis=1).mean())
                yaw_rate = float(np.abs(v[mask, 5]).mean())
                checks[name] = speed < 0.10 and yaw_rate < 0.15
                metrics[name] = {"mean_speed_m_s": speed, "mean_abs_yaw_rate_rad_s": yaw_rate}
    if require_tool:
        from scipy.spatial.transform import Rotation

        valid = all("tool" in row and "palm" in row for row in samples)
        checks["tool_recorded"] = valid
        if valid:
            tool = np.array([r["tool"] for r in samples])
            palm = np.array([r["palm"] for r in samples])
            world_grip = Rotation.from_quat(tool[:, 3:7]).apply([0.165, -0.1425, 0]) + tool[:, :3]
            grip = Rotation.from_quat(palm[:, 3:7]).inv().apply(world_grip - palm[:, :3])
            drift = np.linalg.norm(grip - grip[0], axis=1)
            checks["tool_retained"] = bool(np.isfinite(tool).all() and drift.max() < 0.02)
            metrics["max_grip_point_drift_m"] = float(drift.max())
            first_motion = next(
                (
                    i
                    for i, row in enumerate(samples)
                    if np.linalg.norm(row.get("command", [0, 0, 0])) > 0.05
                ),
                None,
            )
            settled = np.flatnonzero(t >= 2)
            reference = (
                first_motion
                if first_motion is not None
                else (int(settled[0]) if len(settled) else 0)
            )
            rotation = float(grip_rotation_drift_deg(samples[reference:]).max())
            checks["tool_orientation_retained"] = rotation < 15.0
            metrics["max_grip_rotation_deg"] = rotation
            metrics["grip_rotation_reference_time_s"] = float(t[reference])
            metrics["initial_grip_settling_rotation_deg"] = float(
                grip_rotation_drift_deg(samples[: reference + 1]).max()
            )
    return {"passed": all(checks.values()), "checks": checks, "metrics": metrics}
