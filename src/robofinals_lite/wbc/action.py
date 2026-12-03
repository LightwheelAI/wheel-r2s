"""65 task commands; Homie owns legs/waist, task owns arms/hands."""

import numpy as np
import torch
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils.configclass import configclass

from ..compat import as_torch
from ..paths import asset
from .heading_hold import ImuHeadingHold
from .homie import BODY_JOINTS, HomieV2


class WBCAction(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not np.isclose(env.step_dt, 0.02):
            raise ValueError("Homie V2 requires 50 Hz control")
        names = self._asset.joint_names
        self.lower_ids = [names.index(n) for n in BODY_JOINTS[:15]]
        self.upper_joint_names = [n for n in names if n not in BODY_JOINTS[:15]]
        self.upper_ids = [names.index(n) for n in self.upper_joint_names]
        self.homie = HomieV2(asset("assets/homie_v2/stand.onnx").parent, self.num_envs)
        self._raw_actions = torch.zeros((self.num_envs, self.action_dim), device=self.device)
        self._processed_actions = as_torch(self._asset.data.default_joint_pos).clone()
        self.initial_action = torch.zeros_like(self._raw_actions)
        self.initial_action[:, 3] = cfg.default_base_height
        self.initial_action[:, 7:] = self._processed_actions[:, self.upper_ids]
        if cfg.initial_upper_positions is not None:
            self.initial_action[:, 7:] = torch.tensor(
                [cfg.initial_upper_positions[n] for n in self.upper_joint_names],
                device=self.device,
            )
        prefix = torch.tensor(
            [
                [-0.2, 0.2],
                [-0.2, 0.2],
                [-0.4, 0.4],
                [0.64, 0.78],
                [-0.3, 0.3],
                [-0.3, 0.3],
                [-0.3, 0.3],
            ],
            device=self.device,
        )
        self.action_bounds = torch.cat(
            [
                prefix[None].expand(self.num_envs, -1, -1),
                as_torch(self._asset.data.soft_joint_pos_limits)[:, self.upper_ids],
            ],
            dim=1,
        )
        self._bounds_cpu = self.action_bounds.cpu().numpy()
        self.action_names = [
            "body_vx",
            "body_vy",
            "yaw_rate",
            "pelvis_height",
            "torso_roll",
            "torso_pitch",
            "torso_yaw",
            *self.upper_joint_names,
        ]
        self.action_units = ["m/s", "m/s", "rad/s", "m", "rad", "rad", "rad"] + ["rad"] * len(
            self.upper_ids
        )
        self.heading_hold = ImuHeadingHold(
            sample_dt=env.physics_dt,
            control_dt=env.step_dt,
            gain=cfg.heading_hold_gain,
            device=self.device,
            num_envs=self.num_envs,
        )

    @property
    def action_dim(self):
        return 7 + len(self.upper_joint_names)

    @property
    def raw_actions(self):
        return self._raw_actions

    @property
    def processed_actions(self):
        return self._processed_actions

    def process_actions(self, actions):
        if actions.shape != self._raw_actions.shape:
            raise ValueError("Invalid WBC command shape or nonfinite action")
        # Homie runs on CPU. Validate its required copy instead of introducing
        # two additional GPU scalar synchronizations for the same commands.
        command = actions.detach().cpu().numpy().copy()
        if not np.isfinite(command).all():
            raise ValueError("Invalid WBC command shape or nonfinite action")
        low, high = self._bounds_cpu[..., 0], self._bounds_cpu[..., 1]
        if ((command < low - 1e-6) | (command > high + 1e-6)).any():
            raise ValueError("Action exceeds physical bounds")
        self._raw_actions.copy_(actions)
        command[:, :3] = self.heading_hold.correct(command[:, :3])
        data = self._asset.data
        # Transfer proprioception once per control step. Joint ordering and
        # 1 kHz IMU integration remain unchanged.
        packed = (
            torch.cat(
                [
                    as_torch(data.joint_pos),
                    as_torch(data.joint_vel),
                    as_torch(data.projected_gravity_b),
                    as_torch(data.root_link_ang_vel_b),
                ],
                dim=1,
            )
            .detach()
            .cpu()
            .numpy()
        )
        joints = len(self._asset.joint_names)
        lower = self.homie.infer(
            packed[:, :joints],
            packed[:, joints : 2 * joints],
            self._asset.joint_names,
            packed[:, 2 * joints : 2 * joints + 3],
            packed[:, 2 * joints + 3 :],
            command,
        )
        self._processed_actions[:, self.lower_ids] = torch.as_tensor(lower, device=self.device)
        self._processed_actions[:, self.upper_ids] = actions[:, 7:]
        # The target is held for all 20 physics steps; Isaac Lab writes it to
        # Newton every substep. Only the IMU estimator changes at 1 kHz.
        self._asset.set_joint_position_target(self._processed_actions)

    def apply_actions(self):
        if hasattr(self, "native_imu"):
            # Actual sampling runs inside the backend graph, once per substep.
            self.heading_hold.samples += self._env.cfg.decimation
            return
        data = self._asset.data
        self.heading_hold.update(
            as_torch(data.projected_gravity_b), as_torch(data.root_link_ang_vel_b)
        )

    def reset(self, env_ids=None):
        if env_ids is not None and len(env_ids) == 0:
            return
        ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[ids] = self.initial_action[ids]
        self._processed_actions[ids] = as_torch(self._asset.data.default_joint_pos)[ids]
        cpu_ids = None if env_ids is None else env_ids.cpu().numpy()
        self.homie.reset(cpu_ids)
        self.heading_hold.reset(cpu_ids)
        if self.cfg.hold_heading_at_reset:
            self.heading_hold.active[slice(None) if cpu_ids is None else cpu_ids] = True


@configclass
class WBCActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = WBCAction
    default_base_height: float = 0.74
    heading_hold_gain: float = 1.5
    initial_upper_positions: dict[str, float] | None = None
    hold_heading_at_reset: bool = False
