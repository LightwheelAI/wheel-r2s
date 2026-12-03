"""Robot sensor observations; task truth is deliberately absent."""

import torch
from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils.configclass import configclass

from .compat import as_torch
from .paths import asset
from .sensor_buffers import ImageSampleHold
from .sensor_contract import load_profiles


def configure_sensors(cfg):
    """Apply explicit robot-mounted RGB profiles before native scene creation."""
    profiles = load_profiles(
        asset("configs/sensors/profiles.yaml"),
        control_period_s=cfg.sim.dt * cfg.decimation,
        physics_period_s=cfg.sim.dt,
    )
    if cfg.sensor_profile not in profiles["profiles"]:
        raise ValueError(f"Unknown sensor profile: {cfg.sensor_profile}")
    names = profiles["profiles"][cfg.sensor_profile]
    cameras = {name: profiles["cameras"][name] for name in names}
    for name, spec in profiles["cameras"].items():
        camera = None
        observation = None
        if name in names:
            camera = TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/" + spec["parent"] + "/" + spec["sensor_name"],
                offset=TiledCameraCfg.OffsetCfg(
                    pos=tuple(spec["position_m"]),
                    rot=tuple(spec["quaternion_xyzw"]),
                    convention=spec["convention"],
                ),
                data_types=["rgb"],
                width=spec["width"],
                height=spec["height"],
                update_period=spec["period_s"],
                update_latest_camera_pose=True,
                spawn=PinholeCameraCfg(
                    focal_length=spec["focal_length"],
                    horizontal_aperture=spec["horizontal_aperture"],
                    vertical_aperture=spec["vertical_aperture"],
                    clipping_range=tuple(spec["clipping_range_m"]),
                    focus_distance=1.0,
                ),
            )
            observation = ObservationTermCfg(func=rgb, params={"camera_name": spec["sensor_name"]})
        setattr(cfg.scene, spec["sensor_name"], camera)
        setattr(cfg.observations.policy, spec["observation_key"], observation)
    return dict(
        profile=cfg.sensor_profile,
        calibration_status=profiles["calibration_status"],
        cameras=cameras,
    )


def proprioception(env):
    data = env.scene["robot"].data
    return torch.cat(
        [
            as_torch(data.joint_pos),
            as_torch(data.joint_vel),
            as_torch(data.projected_gravity_b),
            as_torch(data.root_link_ang_vel_b),
            env.action_manager.action,
        ],
        dim=1,
    ).float()


def rgb(env, camera_name="wheel_ego_camera"):
    if env._initializing:
        # Manager shape inference only; never returned by reset/step.
        camera_cfg = getattr(env.cfg.scene, camera_name)
        return torch.zeros(
            (env.num_envs, camera_cfg.height, camera_cfg.width, 3),
            dtype=torch.uint8,
            device=env.device,
        )
    if env._camera_reset_pending:
        for _ in range(env.cfg.reset_render_count):
            env.sim.render()
        for spec in env.sensor_metadata["cameras"].values():
            env.scene[spec["sensor_name"]].update(0.0, force_recompute=True)
        env._camera_reset_pending = False
    frames = mdp.image(env, SceneEntityCfg(camera_name), normalize=False)[..., :3]
    capture = as_torch(env.scene[camera_name]._timestamp_last_update)
    if camera_name not in env._sensor_rgb_cache:
        env._sensor_rgb_cache[camera_name] = ImageSampleHold(frames, capture)
    # The pinned ObservationManager clones every term immediately, before any
    # further rendering. Let it own the immutable observation with one copy.
    return env._sensor_rgb_cache[camera_name].sample(frames, capture, copy=False)


def sensor_clock(env):
    """Capture time and age from the pinned sensor clock, never object truth.

    Isaac Lab beta2 exposes these counters on SensorBase. They reset per world
    and measure simulated sensor time, rather than wall-clock inference latency.
    """
    result = {}
    for name, spec in env.sensor_metadata["cameras"].items():
        camera = env.scene[spec["sensor_name"]]
        capture = as_torch(camera._timestamp_last_update).clone()
        result[name] = dict(capture_time_s=capture, age_s=as_torch(camera._timestamp) - capture)
    return result


@configclass
class PolicyObservations(ObservationGroupCfg):
    rgb = ObservationTermCfg(func=rgb)
    proprio = ObservationTermCfg(func=proprioception)
    right_wrist_rgb: ObservationTermCfg | None = None
    concatenate_terms = False
    enable_corruption = False


@configclass
class Observations:
    policy = PolicyObservations()
