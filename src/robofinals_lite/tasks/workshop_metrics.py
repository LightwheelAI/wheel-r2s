"""Measured free-screw motion in its initial local X axis (metres/radians)."""

import numpy as np
from scipy.spatial.transform import Rotation


def stroke_metrics(initial_position, initial_quaternion_xyzw, position, quaternion_xyzw):
    r0 = Rotation.from_quat(initial_quaternion_xyzw)
    relative = (r0.inv() * Rotation.from_quat(quaternion_xyzw)).as_rotvec()
    delta = r0.inv().apply(np.asarray(position) - np.asarray(initial_position))
    angle = float(np.degrees(relative[0]))
    residual = float(delta[0] - relative[0] * 0.0015 / (2 * np.pi))
    tilt = float(np.degrees(np.linalg.norm(relative[1:])))
    passed = bool(
        -35 <= angle <= -25
        and abs(residual) < 0.0001
        and np.linalg.norm(delta[1:]) < 0.0005
        and tilt < 3.0
    )
    return {
        "angle_deg": angle,
        "axial_m": float(delta[0]),
        "lateral_m": float(np.linalg.norm(delta[1:])),
        "pitch_residual_m": residual,
        "tilt_deg": tilt,
        "rotation_and_pitch_passed": passed,
    }


def validate_stroke(samples):
    """Judge pickup, engagement, screw motion, withdrawal and continued grip."""
    if not samples:
        return {"passed": False, "reason": "No measured states"}
    first, last = samples[0], samples[-1]
    pickup = [row for row in samples if 11 <= row["time_s"] <= 13]
    if not pickup:
        return {"passed": False, "reason": "Pickup phase not reached"}
    baseline = pickup[-1]
    motion = stroke_metrics(
        baseline["screw"][:3], baseline["screw"][3:7], last["screw"][:3], last["screw"][3:7]
    )

    def grip_in_palm(row):
        tool, palm = np.asarray(row["tool"]), np.asarray(row["palm"])
        point = tool[:3] + Rotation.from_quat(tool[3:7]).apply([0.165, -0.1425, 0.0])
        return Rotation.from_quat(palm[3:7]).inv().apply(point - palm[:3])

    def socket_error(row):
        tool, screw = np.asarray(row["tool"]), np.asarray(row["screw"])
        rt, rs = Rotation.from_quat(tool[3:7]), Rotation.from_quat(screw[3:7])
        socket = tool[:3] + rt.apply([0.0036, 0, 0])
        hex_center = screw[:3] + rs.apply([0.014, 0, 0])
        return float(np.linalg.norm(socket - hex_center)), float(
            np.dot(socket - hex_center, rs.apply([1, 0, 0]))
        )

    baseline_grip = grip_in_palm(baseline)
    drift = max(
        float(np.linalg.norm(grip_in_palm(row) - baseline_grip))
        for row in samples
        if row["time_s"] >= baseline["time_s"]
    )
    engagement = [socket_error(row)[0] for row in samples if 29 <= row["time_s"] <= 32]
    checks = {
        "duration_at_least_60_s": last["time_s"] >= 60.0,
        "pickup_lift_at_least_8_cm": min(row["tool"][2] for row in pickup) - first["tool"][2]
        > 0.08,
        "socket_engaged_within_4_mm": bool(engagement and min(engagement) < 0.004),
        "screw_rotation_and_pitch": motion["rotation_and_pitch_passed"],
        "grip_point_drift_under_20_mm": drift < 0.02,
        "socket_withdrawn_at_least_4_cm": socket_error(last)[1] > 0.04,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "screw_motion_from_pickup": motion,
        "grip_point_max_drift_m": drift,
        "engagement_min_error_m": min(engagement) if engagement else None,
        "final_socket_axial_clearance_m": socket_error(last)[1],
    }
