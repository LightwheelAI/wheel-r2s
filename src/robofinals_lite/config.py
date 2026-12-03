"""One explicit native Isaac Lab task configuration; SI units, XYZW quaternions."""

import json

import numpy as np
import yaml
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
from isaaclab.sim import (
    ArticulationRootPropertiesCfg,
    RigidBodyPropertiesCfg,
    SimulationCfg,
    UsdFileCfg,
)
from isaaclab.utils.configclass import configclass

from .newton.config import physics_cfg
from .paths import asset
from .sensors import Observations
from .wbc.action import WBCActionCfg


def task_reward(env):
    # Isaac Lab multiplies reward terms by dt; the ledger already uses dt.
    return env.task.update().reward / env.step_dt


def task_success(env):
    return env.task.update().success


def task_failure(env):
    return env.task.update().failure


def randomize_tool(env, env_ids):
    import torch

    from .compat import as_torch

    if not env.cfg.randomization_m or not len(env_ids):
        return
    tool = env.scene["tool"]
    pose = as_torch(tool.data.default_root_state)[env_ids, :7].clone()
    pose[:, :3] += env.scene.env_origins[env_ids]
    pose[:, :2] += (
        torch.rand((len(env_ids), 2), device=env.device) * 2 - 1
    ) * env.cfg.randomization_m
    tool.write_root_pose_to_sim(pose, env_ids=env_ids)


@configclass
class SceneCfg(InteractiveSceneCfg):
    Scene: AssetBaseCfg = None
    robot: ArticulationCfg = None
    tool: RigidObjectCfg = None
    screw: RigidObjectCfg = None
    feet_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link", history_length=1
    )
    tool_hand_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/hand/north/north/right_.*",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/tool/Tool"],
        history_length=1,
    )
    wheel_ego_camera: TiledCameraCfg | None = None
    wheel_right_wrist_camera: TiledCameraCfg | None = None
    finger_screw_contact: ContactSensorCfg | None = None


@configclass
class Actions:
    wbc = WBCActionCfg(asset_name="robot")


@configclass
class Events:
    reset_all: EventTermCfg = EventTermCfg(
        func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
    )
    atomic_initial: EventTermCfg | None = None
    randomize: EventTermCfg = EventTermCfg(func=randomize_tool, mode="reset")


@configclass
class Rewards:
    progress = RewardTermCfg(func=task_reward, weight=1.0)


@configclass
class Terminations:
    success = TerminationTermCfg(func=task_success)
    failure = TerminationTermCfg(func=task_failure)
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)


@configclass
class WheelEnvCfg(ManagerBasedRLEnvCfg):
    sim = SimulationCfg(
        dt=0.001,
        gravity=(0.0, 0.0, -9.81),
        render_interval=40,
        physics=physics_cfg(),
        use_newton_actuators=True,
    )
    scene = SceneCfg(num_envs=1, env_spacing=30.0, replicate_physics=False)
    observations = Observations()
    actions = Actions()
    events = Events()
    rewards = Rewards()
    terminations = Terminations()
    decimation = 20
    # Resolve the task default before Isaac Lab validates the configuration.
    # Explicit user durations, including short reset tests, remain authoritative.
    episode_length_s: float | None = None
    randomization_m = 0.002
    record_diagnostics = False
    record_contact_diagnostics = False
    optimize_actuator_dispatch = True
    optimize_convex_support = True
    capacity_audit = False
    sensor_profile = "head"
    task_mode = "wrench"
    capacity_profile = "wheel"
    reset_render_count = 1
    compact_terminal_observation = False
    record_episode_validation = True
    seed = 42
    rerender_on_reset = False
    num_rerenders_on_reset = 0
    wait_for_textures = False

    def __post_init__(self):
        source = yaml.safe_load(asset("configs/wheel_source.yml").read_text())
        manifest = json.loads(asset("assets/ZAIWheelLug/manifest.json").read_text())
        self.scene.Scene = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Scene",
            spawn=UsdFileCfg(usd_path=str(asset("assets/ZAIWheelLug/background.usd"))),
        )
        q = {
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "left_elbow_joint": 0.7,
            "right_elbow_joint": 0.7,
        }
        q.update(source["biped_initial_hand_positions"])
        q.update(source["biped_initial_arm_positions"])
        self.scene.robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            soft_joint_pos_limit_factor=1.0,
            spawn=UsdFileCfg(
                usd_path=str(asset("assets/WorkshopWheel/robot/g1_sharpa_floating.usda")),
                activate_contact_sensors=True,
                rigid_props=RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    linear_damping=0.0,
                    angular_damping=0.0,
                    max_linear_velocity=1000.0,
                    max_angular_velocity=1000.0,
                    max_depenetration_velocity=1.0,
                    retain_accelerations=False,
                    solver_position_iteration_count=4,
                    solver_velocity_iteration_count=0,
                ),
                articulation_props=ArticulationRootPropertiesCfg(
                    enabled_self_collisions=True,
                    solver_position_iteration_count=4,
                    solver_velocity_iteration_count=0,
                ),
            ),
            # Match the original composition's float32 placement before USD import.
            # The importer's local joint transforms depend on this authoring precision.
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(
                    map(float, np.asarray(source["biped_initial_position"], dtype=np.float32))
                ),
                rot=tuple(source["biped_initial_rotation"]),
                joint_pos=q,
                joint_vel={".*": 0.0},
            ),
            actuators={
                "hips": ImplicitActuatorCfg(
                    joint_names_expr=[".*_hip_.*"],
                    stiffness=150.0,
                    damping=2.0,
                    effort_limit_sim=200.0,
                    armature=0.03,
                ),
                "knees": ImplicitActuatorCfg(
                    joint_names_expr=[".*_knee_joint"],
                    stiffness=200.0,
                    damping=4.0,
                    effort_limit_sim=278.0,
                    armature=0.03,
                ),
                "ankles": ImplicitActuatorCfg(
                    joint_names_expr=[".*_ankle_.*"],
                    stiffness=40.0,
                    damping=2.0,
                    effort_limit_sim=50.0,
                    armature=0.03,
                ),
                "waist": ImplicitActuatorCfg(
                    joint_names_expr=["waist_.*"],
                    stiffness=250.0,
                    damping=5.0,
                    effort_limit_sim=50.0,
                    armature=0.03,
                ),
                "arms": ImplicitActuatorCfg(
                    joint_names_expr=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"],
                    stiffness=400.0,
                    damping=8.0,
                    effort_limit_sim={
                        ".*_(shoulder_.*|elbow|wrist_roll)_joint": 25.0,
                        ".*_wrist_(pitch|yaw)_joint": 5.0,
                    },
                    armature=0.01,
                ),
                "hands": ImplicitActuatorCfg(
                    joint_names_expr=["(left|right)_(thumb|index|middle|ring|pinky).*"],
                    stiffness=100.0,
                    damping=1.0,
                    effort_limit_sim=1.0,
                ),
            },
        )
        for name in ("tool", "screw"):
            item = manifest[name]
            setattr(
                self.scene,
                name,
                RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/" + name,
                    spawn=UsdFileCfg(usd_path=str(asset(f"assets/ZAIWheelLug/{name}.usd"))),
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=tuple(item["position"]), rot=tuple(item["quaternion_xyzw"])
                    ),
                ),
            )
        self.viewer.eye = (-1.45, 2.3, 1.7)
        self.viewer.lookat = (0.5, 3.6, 0.75)
