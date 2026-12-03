"""Native Isaac Lab environment with Newton reset and camera freshness fixes."""

import hashlib
import json

import numpy as np
from gymnasium.spaces import Box, Dict
from gymnasium.vector.utils import batch_space
from isaaclab.envs import ManagerBasedRLEnv

from .newton.config import configure_capacity, install
from .newton.runtime import optimize_runtime
from .newton.state import NewtonStateSynchronizer
from .paths import asset
from .sensors import configure_sensors, sensor_clock
from .tasks.progress import WheelTask
from .tasks.specification import INSTRUCTIONS, configure_task


class WheelEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        if cfg.reset_render_count < 1:
            raise ValueError("Reset requires at least one render of the restored state")
        configure_task(cfg)
        self.sensor_metadata = configure_sensors(cfg)
        configure_capacity(cfg)
        # Hand/tool force matrices are audit-only, never actor/reward inputs.
        # Avoid their 1 kHz sensor reduction unless explicitly requested. This
        # does not disable collisions, contact forces, or foot-force sensing.
        if not cfg.record_contact_diagnostics:
            cfg.scene.tool_hand_contact = None
        # Newton's collision buffer is global; MuJoCo's nconmax is per world.
        # Preserve the reference capacity for each cloned environment.
        cfg.sim.physics.collision_cfg.rigid_contact_max = (
            cfg.sim.physics.solver_cfg.nconmax * cfg.scene.num_envs
        )
        install(cfg)
        self._initializing = True
        self._camera_reset_pending = True
        self._sensor_rgb_cache = {}
        self._stepping = False
        self._requested_state = None
        self.newton_state = NewtonStateSynchronizer()
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        optimize_runtime(self.scene, capture_actuators=cfg.optimize_actuator_dispatch)
        from isaaclab_newton.physics import NewtonManager

        self.collision_acceleration = dict(enabled=False)
        if cfg.optimize_convex_support:
            from .newton.convex_support import install_convex_support

            self.collision_acceleration = install_convex_support(
                NewtonManager._model, NewtonManager._collision_pipeline
            )
        if self._physics_handles_decimation:
            from .wbc.native_imu import NativeImuSampler

            action = self.action_manager.get_term("wbc")
            action.native_imu = NativeImuSampler(self, action.heading_hold)
            if self.sim.physics_manager._decimation != self.cfg.decimation:
                raise RuntimeError("Newton decimation does not match the control period")
        self.task = WheelTask(self)
        self._capacity_guard = None
        if cfg.capacity_profile != "reference":
            from .newton.capacity import CapacityGuard

            self._capacity_guard = CapacityGuard(self)
        self.capacity_probe = None
        if cfg.capacity_audit:
            from .newton.capacity import CapacityProbe

            self.capacity_probe = CapacityProbe(self)
        # Compile all new callbacks before the first reset, never during an
        # episode: upstream graph warmup executes physics eagerly once.
        NewtonManager._graph_capture_pending = True
        self.newton_state.prepare_runtime(self)
        if self.capacity_probe is not None:
            self.capacity_probe.clear()
        if self._capacity_guard is not None:
            self._capacity_guard.fault.zero_()
        from isaaclab.sim.utils.stage import get_current_stage

        from .rendering import apply_render_profile

        path = asset("assets/ZAIWheelLug/replay_render.json")
        profile = json.loads(path.read_text())
        profile.update(
            source_path=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
        self.visual_audit = apply_render_profile(get_current_stage(), profile, self.num_envs)
        for _ in range(profile["warmup_renders"]):
            self.sim.render()
        self._initializing = False
        action = self.action_manager.get_term("wbc")
        bounds = action.action_bounds[0].cpu().numpy()
        self.single_action_space = Box(bounds[:, 0], bounds[:, 1], dtype=np.float32)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        fields = {"proprio": Box(-np.inf, np.inf, shape=(217,), dtype=np.float32)}
        for camera in self.sensor_metadata["cameras"].values():
            fields[camera["observation_key"]] = Box(
                0, 255, shape=(camera["height"], camera["width"], 3), dtype=np.uint8
            )
        self.single_observation_space = Dict(policy=Dict(fields))
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        head = self.sensor_metadata["cameras"]["head"]
        self.schema = dict(
            version="robofinals.wheel_visual.v1",
            task_mode=cfg.task_mode,
            task_instruction=INSTRUCTIONS[cfg.task_mode],
            control_period_s=self.step_dt,
            physics_period_s=self.physics_dt,
            action_names=action.action_names,
            action_units=action.action_units,
            action_bounds=bounds.tolist(),
            joint_names=list(self.scene["robot"].joint_names),
            proprio_fields=[
                dict(name=name, offset=offset, width=width, unit=unit)
                for name, offset, width, unit in (
                    ("joint_position", 0, 73, "rad"),
                    ("joint_velocity", 73, 73, "rad/s"),
                    ("imu_gravity", 146, 3, "unit vector; pelvis frame"),
                    ("imu_gyro", 149, 3, "rad/s; pelvis frame"),
                    ("previous_action", 152, 65, "action_units"),
                )
            ],
            rgb=dict(
                shape=[self.num_envs, head["height"], head["width"], 3],
                dtype="uint8",
                order="RGB NHWC",
                period_s=head["period_s"],
            ),
            privileged_actor_inputs=False,
            privileged_controller_inputs=False,
            calibration_status="provisional; hardware parameters unavailable",
            torque_or_preload_verified=False,
            capacity_profile=cfg.capacity_profile,
            sensors=self.sensor_metadata,
        )
        expected = json.loads(asset("configs/g1_sharpa_contract.json").read_text())
        for key in ("joint_names", "action_names", "action_units"):
            if self.schema[key] != expected[key]:
                raise RuntimeError(f"Robot asset changed the recorded {key} contract")

    def _reset_idx(self, env_ids):
        if self._stepping and len(env_ids):
            # Preserve the actual terminal observation for time-limit bootstrap.
            obs = self.observation_manager.compute()
            if self.cfg.compact_terminal_observation:
                # Explicit row mapping; the legacy dense interface remains the default.
                obs = {
                    group: {name: value[env_ids] for name, value in fields.items()}
                    for group, fields in obs.items()
                }
                self.extras["final_observation_env_ids"] = env_ids.clone()
            # ObservationManager already owns independent clones of every term.
            self.extras["final_observation"] = obs
            self.extras["final_observation_mask"] = self.reset_buf.clone()
            if self.cfg.record_episode_validation:
                self.extras["episode_validation"] = {
                    int(i): self.task.validate_episode(int(i)) for i in env_ids.cpu().tolist()
                }
        super()._reset_idx(env_ids)
        for cache in self._sensor_rgb_cache.values():
            cache.reset(env_ids)
        if self._requested_state is not None:
            state, is_relative = self._requested_state
            self.scene.reset_to(state, env_ids, is_relative=is_relative)
        self.newton_state.reset_episode_buffers(self, env_ids)
        # A reset changes geometry without advancing the physics-step count.
        # Allow renderer backends to upload those transforms at this same step.
        if len(env_ids):
            self.sim.render_context.reset_transform_cadence()
        if hasattr(self, "task"):
            self.task.reset(env_ids)
        self._camera_reset_pending = True

    def reset_to(self, state, env_ids=None, seed=None, is_relative=False):
        self._requested_state = (state, is_relative)
        try:
            return self.reset(seed=seed, env_ids=env_ids)
        finally:
            self._requested_state = None

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        info["sensor_clock"] = sensor_clock(self)
        return obs, info

    def step(self, action):
        self.extras.pop("final_observation", None)
        self.extras.pop("final_observation_mask", None)
        self.extras.pop("final_observation_env_ids", None)
        self.extras.pop("episode_validation", None)
        self._stepping = True
        try:
            result = super().step(action)
            if self._capacity_guard is not None:
                self._capacity_guard.check()
            result[-1]["sensor_clock"] = sensor_clock(self)
            return result
        finally:
            self._stepping = False

    def close(self):
        if getattr(self, "capacity_probe", None) is not None:
            self.capacity_probe.close()
        if getattr(self, "_capacity_guard", None) is not None:
            self._capacity_guard.close()
        super().close()
