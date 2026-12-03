# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# Copyright 2026 Lightwheel Team
# SPDX-License-Identifier: Apache-2.0
"""Homie V2's 86 x 6 sensor history and standing/walking ONNX inference.

Adapted from GR00T DecoupledWBC. Upper-body IK, URDF parsing and teleoperation
are not needed: the environment explicitly commands its arms and Sharpa hands.
"""

import numpy as np
import onnxruntime as ort

from .proprioception import homie_v2_observation

BODY_JOINTS = [
    f"{s}_{j}_joint"
    for s in ("left", "right")
    for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]
BODY_JOINTS += [f"waist_{j}_joint" for j in ("yaw", "roll", "pitch")]
BODY_JOINTS += [
    f"{s}_{j}_joint"
    for s in ("left", "right")
    for j in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    )
]
LOWER_DEFAULT = np.array(
    [-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0], dtype=np.float32
)
BODY_DEFAULT = np.pad(LOWER_DEFAULT, (0, 14))
ORDER = {name: i for i, name in enumerate(BODY_JOINTS)}


class HomieV2:
    def __init__(self, checkpoint_dir, num_envs=1):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.sessions = [
            ort.InferenceSession(
                str(checkpoint_dir / (name + ".onnx")),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            for name in ("stand", "walk")
        ]
        self.num_envs = num_envs
        self.history = np.zeros((num_envs, 6, 86), dtype=np.float32)
        self.previous = np.zeros((num_envs, 15), dtype=np.float32)
        self.fresh = np.ones(num_envs, dtype=bool)
        self.cmd = np.zeros((num_envs, 3), dtype=np.float32)
        self.last_policy_mode = None
        self.policy_modes = ["standing"] * num_envs

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else np.asarray(env_ids)
        self.history[ids] = 0
        self.previous[ids] = 0
        self.cmd[ids] = 0
        self.fresh[ids] = True
        for i in range(self.num_envs) if env_ids is None else env_ids:
            self.policy_modes[i] = "standing"

    def infer(self, q, dq, joint_names, gravity, gyro, command):
        sensors = homie_v2_observation(q, dq, joint_names, ORDER, gravity, gyro)
        # Preserve the reference gravity reconstruction and float32 boundaries.
        quat = sensors["floating_base_pose"][:, 3:7]
        w, x, y, z = quat.T
        g = np.stack(
            [2 * (w * y - x * z), -2 * (y * z + w * x), -(w * w - x * x - y * y + z * z)], axis=1
        )
        self.cmd[:] = command[:, :3]
        self.previous[self.fresh] = ((sensors["q"][self.fresh, :15] - LOWER_DEFAULT) / 0.25).astype(
            np.float32
        )
        obs = np.empty((self.num_envs, 86), dtype=np.float32)
        obs[:, :3] = self.cmd * np.array([2.0, 2.0, 0.5], dtype=np.float32)
        obs[:, 3:7] = command[:, 3:7]
        obs[:, 7:10] = sensors["floating_base_vel"][:, 3:6] * 0.5
        obs[:, 10:13] = g
        obs[:, 13:42] = sensors["q"] - BODY_DEFAULT
        obs[:, 42:71] = sensors["dq"] * 0.05
        obs[:, 71:] = self.previous
        self.history[:, :-1] = self.history[:, 1:]
        self.history[:, -1] = obs
        self.history[self.fresh] = obs[self.fresh, None, :]
        self.fresh[:] = False
        walking = np.linalg.norm(self.cmd, axis=1) >= 0.05
        for mode, model in enumerate(self.sessions):
            ids = np.flatnonzero(walking == bool(mode))
            if len(ids):
                self.previous[ids] = model.run(
                    None, {model.get_inputs()[0].name: self.history[ids].reshape(len(ids), 516)}
                )[0]
        self.last_policy_mode = "walking" if walking[0] else "standing"
        self.policy_modes = ["walking" if value else "standing" for value in walking]
        return self.previous * 0.25 + LOWER_DEFAULT
