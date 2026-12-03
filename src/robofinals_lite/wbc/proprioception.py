"""Homie V2 input contract using encoders and a base IMU only.

No world translation, linear velocity, object pose or contact measurement is
accepted here. The quaternion is reconstructed from gravity with arbitrary
heading; Homie V2 uses it only to project gravity back into the body frame.
"""

import numpy as np


def homie_v2_observation(q, dq, joint_names, joint_order, gravity_b, gyro_b):
    q, dq, gravity_b, gyro_b = [np.asarray(v) for v in (q, dq, gravity_b, gyro_b)]
    n = len(q)
    if q.shape != dq.shape or q.shape != (n, len(joint_names)):
        raise ValueError("Encoder shapes do not match joint names")
    if gravity_b.shape != (n, 3) or gyro_b.shape != (n, 3):
        raise ValueError("IMU requires body-frame gravity direction and angular velocity")
    if not all(np.isfinite(v).all() for v in (q, dq, gravity_b, gyro_b)):
        raise ValueError("Nonfinite proprioception")
    norm = np.linalg.norm(gravity_b, axis=1, keepdims=True)
    if (norm < 1e-6).any():
        raise ValueError("Invalid IMU gravity direction")
    g = gravity_b / norm
    # Rotation mapping measured body gravity onto world -Z; no measured yaw.
    quat = np.c_[1 - g[:, 2], -g[:, 1], g[:, 0], np.zeros(n)]
    upside_down = np.linalg.norm(quat, axis=1) < 1e-6
    quat[upside_down] = [0, 1, 0, 0]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    mapped_q = np.zeros((n, len(joint_order)), dtype=np.float32)
    mapped_dq = np.zeros_like(mapped_q)
    for i, name in enumerate(joint_names):
        if name in joint_order:
            mapped_q[:, joint_order[name]] = q[:, i]
            mapped_dq[:, joint_order[name]] = dq[:, i]
    return dict(
        q=mapped_q,
        dq=mapped_dq,
        floating_base_pose=np.c_[np.zeros((n, 3)), quat],
        floating_base_vel=np.c_[np.zeros((n, 3)), gyro_b],
    )
