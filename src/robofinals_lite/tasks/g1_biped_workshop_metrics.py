"""Physical success checks independent of the workshop planner's phase timers."""

import numpy as np
from scipy.spatial.transform import Rotation

from .g1_biped_metrics import grip_point_in_palm, grip_rotation_drift_deg, minimum_sole_height
from .workshop_metrics import stroke_metrics


def socket_measurement(row):
    """Socket/head center separation and clearance along the screw's X axis."""
    tool, screw = np.array(row["tool"]), np.array(row["screw"])
    rt, rs = Rotation.from_quat(tool[3:7]), Rotation.from_quat(screw[3:7])
    delta = tool[:3] + rt.apply([0.0036, 0, 0]) - screw[:3] - rs.apply([0.014, 0, 0])
    return float(np.linalg.norm(delta)), float(delta @ rs.apply([1, 0, 0]))


def validate_biped_workshop(samples, *, facing_tolerance_deg=None):
    if not samples:
        return {"passed": False, "reason": "No measured states"}
    for key in ("root", "rpy_rad", "tool", "palm", "screw", "feet", "foot_forces", "command"):
        if not np.isfinite(np.asarray([row[key] for row in samples])).all():
            return {"passed": False, "reason": f"Non-finite measured {key}"}
    first, last = samples[0], samples[-1]
    pickup = next(
        (i for i, row in enumerate(samples) if row["tool"][2] - first["tool"][2] > 0.08), None
    )
    if pickup is None:
        return {"passed": False, "reason": "Tool has not been picked up"}
    baseline = samples[pickup]
    grip = grip_point_in_palm(baseline)
    drift = max(float(np.linalg.norm(grip_point_in_palm(row) - grip)) for row in samples[pickup:])
    first_motion = next(
        (i for i in range(pickup, len(samples)) if np.linalg.norm(samples[i]["command"]) > 0.05),
        pickup,
    )
    rotation_drift = float(grip_rotation_drift_deg(samples[first_motion:]).max())
    motion = stroke_metrics(
        baseline["screw"][:3], baseline["screw"][3:7], last["screw"][:3], last["screw"][3:7]
    )
    navigation = [row for row in samples[pickup:] if np.linalg.norm(row["command"]) > 0.05]
    foot_lift = (
        np.ptp(np.array([row["feet"] for row in navigation])[:, :, 2], axis=0)
        if navigation
        else np.zeros(2)
    )
    force = (
        np.array([row["foot_forces"] for row in navigation]) if navigation else np.zeros((1, 2, 3))
    )
    stance = force[:, :, 2] > 30
    single_support = [int(np.sum(stance[:, i] & ~stance[:, 1 - i])) for i in (0, 1)]
    # The final approach may return toward the pickup location. Measure the
    # largest actual excursion with the tool, rather than only endpoint delta.
    distance = max(
        float(np.linalg.norm(np.array(row["root"][:2]) - baseline["root"][:2]))
        for row in samples[pickup:]
    )
    yaw = np.unwrap([row["rpy_rad"][2] for row in samples[pickup:]])
    tilt = max(float(np.linalg.norm(row["rpy_rad"][:2])) for row in samples)

    engagement = min(socket_measurement(row)[0] for row in samples[pickup:])
    clearance = socket_measurement(last)[1]
    sole_height = minimum_sole_height(samples)
    checks = {
        "upright": min(row["root"][2] for row in samples) > 0.6 and tilt < 0.35,
        "feet_do_not_tunnel_through_floor": sole_height is not None and sole_height > -0.01,
        "pickup_lift_at_least_8_cm": True,
        "carried_at_least_15_cm": distance > 0.15,
        "turned_at_least_45_degrees": bool(abs(yaw[-1] - yaw[0]) > np.pi / 4),
        "both_feet_lift": bool(np.all(foot_lift > 0.02)),
        "alternating_support": min(single_support) > 5,
        "grip_point_drift_under_20_mm": drift < 0.02,
        "grip_rotation_under_15_degrees": rotation_drift < 15.0,
        "socket_engaged_within_4_mm": engagement < 0.004,
        "screw_rotation_and_pitch": motion["rotation_and_pitch_passed"],
        "socket_withdrawn_at_least_4_cm": clearance > 0.04,
    }
    facing = None
    if facing_tolerance_deg is not None:
        # A mounting task needs a facing work stance, not an arbitrary net turn.
        # The biped walk/turn/stop regression remains a separate controller test.
        checks.pop("turned_at_least_45_degrees")
        engaged = [row for row in samples[pickup:] if socket_measurement(row)[0] < 0.03]
        errors = []
        for row in engaged:
            inward = -Rotation.from_quat(row["screw"][3:7]).apply([1, 0, 0])
            target = np.arctan2(inward[1], inward[0])
            yaw_error = (row["rpy_rad"][2] - target + np.pi) % (2 * np.pi) - np.pi
            errors.append(abs(float(np.degrees(yaw_error))))
        facing = max(errors) if errors else None
        checks["facing_wheel_during_engagement"] = (
            facing is not None and facing <= facing_tolerance_deg
        )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "screw_motion": motion,
        "max_grip_drift_m": drift,
        "max_grip_rotation_deg": rotation_drift,
        "grip_rotation_reference_time_s": samples[first_motion]["time_s"],
        "max_rotation_since_pickup_deg": float(grip_rotation_drift_deg(samples[pickup:]).max()),
        "pickup_time_s": baseline["time_s"],
        "carried_distance_m": distance,
        "turn_angle_rad": float(yaw[-1] - yaw[0]),
        "foot_lift_range_m": foot_lift.tolist(),
        "single_support_samples": single_support,
        "engagement_min_error_m": engagement,
        "final_socket_clearance_m": clearance,
        "max_tilt_rad": tilt,
        "minimum_sole_height_m": sole_height,
        "maximum_work_heading_error_deg": facing,
    }
