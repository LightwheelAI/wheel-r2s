"""Wheel reward and acceptance state; never exposed as actor observations."""

import numpy as np
from scipy.spatial.transform import Rotation

from .episode import EpisodeLedger
from .g1_biped_metrics import (
    capture_biped_states,
    grip_point_in_palm,
    grip_rotation_drift_deg,
    minimum_sole_height,
)
from .g1_biped_workshop_metrics import socket_measurement, validate_biped_workshop
from .workshop_metrics import stroke_metrics


class WorkshopProgress:
    """Constant-time history features; final acceptance remains the batch audit."""

    def __init__(self, first):
        self.initial = first
        self.pickup = self.motion = None
        self.min_root_height = first["root"][2]
        self.max_tilt = 0.0
        self.min_sole = minimum_sole_height([first])
        self.max_grip_drift = self.max_grip_rotation = 0.0
        self.max_pickup_rotation = self.max_carry = self.turn = 0.0
        self.last_yaw = first["rpy_rad"][2]
        self.min_engagement = socket_measurement(first)[0]
        self.foot_min = self.foot_max = None
        self.single_support = np.zeros(2, dtype=int)
        self.last_time = None
        self.max_facing_error = None

    def update(self, row):
        if row["time_s"] == self.last_time:
            return
        self.last_time = row["time_s"]
        self.min_root_height = min(self.min_root_height, row["root"][2])
        self.max_tilt = max(self.max_tilt, float(np.linalg.norm(row["rpy_rad"][:2])))
        self.min_sole = min(self.min_sole, minimum_sole_height([row]))
        if self.pickup is None and row["tool"][2] - self.initial["tool"][2] > 0.08:
            self.pickup = row
            self.last_yaw = row["rpy_rad"][2]
            self.min_engagement = socket_measurement(row)[0]
        if self.pickup is None:
            return
        self.max_grip_drift = max(
            self.max_grip_drift,
            float(np.linalg.norm(grip_point_in_palm(row) - grip_point_in_palm(self.pickup))),
        )
        self.max_pickup_rotation = max(
            self.max_pickup_rotation, float(grip_rotation_drift_deg([self.pickup, row])[-1])
        )
        yaw = row["rpy_rad"][2]
        self.turn += (yaw - self.last_yaw + np.pi) % (2 * np.pi) - np.pi
        self.last_yaw = yaw
        self.max_carry = max(
            self.max_carry,
            float(np.linalg.norm(np.asarray(row["root"][:2]) - self.pickup["root"][:2])),
        )
        self.min_engagement = min(self.min_engagement, socket_measurement(row)[0])
        if socket_measurement(row)[0] < 0.03:
            inward = -Rotation.from_quat(row["screw"][3:7]).apply([1, 0, 0])
            target = np.arctan2(inward[1], inward[0])
            error = abs(
                float(np.degrees((row["rpy_rad"][2] - target + np.pi) % (2 * np.pi) - np.pi))
            )
            self.max_facing_error = (
                error if self.max_facing_error is None else max(self.max_facing_error, error)
            )
        if np.linalg.norm(row["command"]) > 0.05:
            if self.motion is None:
                self.motion = row
            heights = np.asarray(row["feet"])[:, 2]
            self.foot_min = (
                heights.copy() if self.foot_min is None else np.minimum(self.foot_min, heights)
            )
            self.foot_max = (
                heights.copy() if self.foot_max is None else np.maximum(self.foot_max, heights)
            )
            stance = np.asarray(row["foot_forces"])[:, 2] > 30
            self.single_support += stance & ~stance[::-1]
        if self.motion is not None:
            self.max_grip_rotation = max(
                self.max_grip_rotation, float(grip_rotation_drift_deg([self.motion, row])[-1])
            )

    def metrics(self):
        return dict(
            picked_up=self.pickup is not None,
            motion_started=self.motion is not None,
            minimum_root_height_m=self.min_root_height,
            maximum_tilt_rad=self.max_tilt,
            minimum_sole_height_m=self.min_sole,
            maximum_grip_drift_m=self.max_grip_drift,
            maximum_grip_rotation_deg=self.max_grip_rotation,
            maximum_pickup_rotation_deg=self.max_pickup_rotation,
            carried_distance_m=self.max_carry,
            turn_angle_rad=self.turn,
            engagement_min_error_m=self.min_engagement,
            foot_lift_range_m=(
                [0.0, 0.0] if self.foot_min is None else (self.foot_max - self.foot_min).tolist()
            ),
            single_support_samples=self.single_support.tolist(),
        )

    def features(self):
        m = self.metrics()
        scalars = [float(m[k]) for k in list(m)[:11]]
        return np.r_[scalars, m["foot_lift_range_m"], self.single_support]

    def failed(self, row):
        return (
            self.min_root_height <= 0.6
            or self.max_tilt >= 0.35
            or self.min_sole <= -0.01
            or row["tool"][2] < 0.3
            or self.max_grip_drift >= 0.02
            or (self.motion is not None and self.max_grip_rotation >= 15.0)
        )

    def acceptance(self, row, motion):
        """Same physical predicates as the full audit, with bounded work per step."""
        lift = np.zeros(2) if self.foot_min is None else self.foot_max - self.foot_min
        checks = {
            "upright": self.min_root_height > 0.6 and self.max_tilt < 0.35,
            "feet_do_not_tunnel_through_floor": self.min_sole > -0.01,
            "pickup_lift_at_least_8_cm": self.pickup is not None,
            "carried_at_least_15_cm": self.max_carry > 0.15,
            "both_feet_lift": bool(np.all(lift > 0.02)),
            "alternating_support": bool(min(self.single_support) > 5),
            "grip_point_drift_under_20_mm": self.max_grip_drift < 0.02,
            "grip_rotation_under_15_degrees": self.max_grip_rotation < 15.0,
            "socket_engaged_within_4_mm": self.min_engagement < 0.004,
            "screw_rotation_and_pitch": motion["rotation_and_pitch_passed"],
            "socket_withdrawn_at_least_4_cm": socket_measurement(row)[1] > 0.04,
            "facing_wheel_during_engagement": self.max_facing_error is not None
            and self.max_facing_error <= 15.0,
        }
        return {"passed": all(checks.values()), "checks": checks}


class WheelTask:
    """Independent episode state per world; training keeps bounded history."""

    def __init__(self, env):
        self.env = env
        self.progress = [None] * env.num_envs
        self.rows = [None] * env.num_envs
        self.history = [[] for _ in range(env.num_envs)]
        self.motion = [None] * env.num_envs
        self.last_steps = np.full(env.num_envs, -1, dtype=np.int64)
        self._updated = -1
        self.ledger = EpisodeLedger(env.num_envs, env.device, dt=env.step_dt, discount=0.99)
        from .device_progress import DeviceProgress

        self.device_progress = DeviceProgress(env.num_envs, env.device)
        names = env.scene["robot"].body_names
        self.body_ids = tuple(
            names.index(name)
            for name in ("left_ankle_roll_link", "right_ankle_roll_link", "right_arm_link_7")
        )
        self._pending_progress = set(range(env.num_envs))

    @property
    def measured_samples(self):
        return self.history[0]

    def reset(self, env_ids):
        ids = env_ids.cpu().tolist()
        for i in ids:
            self.progress[i] = self.rows[i] = self.motion[i] = None
            self.history[i].clear()
            self.last_steps[i] = -1
        self._updated = -1
        self.ledger.reset(env_ids)
        self.device_progress.reset(env_ids)
        self._pending_progress.update(ids)

    def measure(self, env):
        steps = env.episode_length_buf.cpu().numpy()
        fresh = steps != self.last_steps
        if fresh.any():
            rows = capture_biped_states(env, steps * env.step_dt)
            for i in np.flatnonzero(fresh):
                self.rows[i] = rows[i]
                if env.cfg.record_diagnostics:
                    self.history[i].append(rows[i])
            self.last_steps[:] = steps
        return self.rows[0]

    def validate_episode(self, env_id=0):
        if self.env.cfg.record_diagnostics:
            report = validate_biped_workshop(self.history[env_id], facing_tolerance_deg=15.0)
            # The full audit may return early before pickup. Keep the RL
            # failure measurements even in that case, before auto-reset clears
            # them. These diagnostics never enter the actor or controller.
            progress = self.progress[env_id]
            if progress is not None:
                report["rl_progress"] = progress.metrics()
                report["tool_height_m"] = float(self.rows[env_id]["tool"][2])
                report["rl_failure"] = bool(self.ledger.failure[env_id])
                report["rl_success"] = bool(self.ledger.success[env_id])
            return report
        if self.progress[env_id] is None:
            return dict(passed=False, reason="Episode has no physical samples")
        return dict(
            self.device_progress.acceptance(env_id),
            metrics=self.device_progress.metrics(env_id),
            scope="device-resident incremental physical acceptance",
        )

    def update(self):
        if self._updated != self.env.common_step_counter:
            from robofinals_lite.compat import as_torch

            from .device_progress import ProgressView

            if self.env.cfg.record_diagnostics:
                self.measure(self.env)
            for i in self._pending_progress:
                self.progress[i] = self.motion[i] = ProgressView(self.device_progress, i)
            self._pending_progress.clear()
            scene = self.env.scene
            robot = scene["robot"].data
            tensor = self.device_progress.update(
                as_torch(robot.root_link_pose_w),
                as_torch(robot.body_link_pose_w),
                as_torch(scene["tool"].data.root_link_pose_w),
                as_torch(scene["screw"].data.root_link_pose_w),
                as_torch(scene["feet_contact"].data.net_forces_w),
                self.env.action_manager.get_term("wbc").raw_actions,
                self.body_ids,
                active=self.env.episode_length_buf != self.ledger.last_step,
            )
            self.ledger.update(
                self.env.episode_length_buf, tensor[:, 0], tensor[:, 1].bool(), tensor[:, 2].bool()
            )
            self._updated = self.env.common_step_counter
        return self.ledger

    @staticmethod
    def learning_conditions(row, progress):
        baseline = progress.pickup if progress.pickup is not None else progress.initial
        motion = stroke_metrics(
            baseline["screw"][:3], baseline["screw"][3:], row["screw"][:3], row["screw"][3:]
        )
        separation, clearance = socket_measurement(row)
        grip = Rotation.from_quat(row["tool"][3:]).apply([0.165, -0.1425, 0]) + row["tool"][:3]
        reach = np.exp(-np.linalg.norm(grip - row["palm"][:3]) / 0.15)
        lifted = np.clip((row["tool"][2] - progress.initial["tool"][2]) / 0.08, 0, 1)
        carry = np.clip(progress.max_carry / 0.15, 0, 1)
        aligned = np.exp(-separation / 0.08) if progress.pickup is not None else 0.0
        turned = (
            np.clip(-motion["angle_deg"] / 32, 0, 1) if progress.min_engagement < 0.004 else 0.0
        )
        withdrawn = np.clip((clearance - 0.005) / 0.04, 0, 1) if turned >= 25 / 32 else 0.0
        potential = (
            0.1 * reach
            + 0.15 * lifted
            + 0.15 * carry
            + 0.15 * aligned
            + 0.2 * turned
            + 0.25 * withdrawn
        )
        failure = progress.failed(row)
        validation = None
        candidate = False
        if (
            not failure
            and progress.pickup is not None
            and motion["rotation_and_pitch_passed"]
            and clearance > 0.04
        ):
            validation = progress.acceptance(row, motion)
            candidate = validation["passed"]
        return potential, candidate, failure, motion
