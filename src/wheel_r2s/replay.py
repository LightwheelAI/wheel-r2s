"""Run one state-only Newton replay in a fresh process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from .bundle import load_bundle
from .submission import BASELINE, CONTROL_STEPS, ROOT, TOOL, load


def configure_state_only(cfg):
    cfg.observations.policy.rgb = None
    return {
        "cameras": {"head": {"observation_key": "rgb", "height": 240, "width": 320, "period_s": .04}},
        "profile": "state_only", "calibration_status": "RGB disabled for fixed controls",
    }


def capture_graph(env, first_action, initial, reset_kwargs):
    import warp as wp
    from isaaclab.physics import PhysicsManager
    from isaaclab_newton.physics import NewtonManager

    # Warm the kernels before graph capture and restore the full initial state.
    env.step(first_action)
    wp.synchronize_device(env.device)
    manager = env.sim.physics_manager
    simulate = manager._simulate_full if manager._is_all_graphable() else manager._simulate_physics_only
    PhysicsManager._cfg.use_cuda_graph = True
    with wp.ScopedDevice(env.device), wp.ScopedCapture() as capture:
        simulate()
    NewtonManager._graph = capture.graph
    NewtonManager._graph_capture_pending = False
    env.reset_to(initial, **reset_kwargs)


def run(candidate, output, steps, *, asset_bundle=False):
    if asset_bundle:
        assets, poses, actions = load_bundle(candidate)
    output.mkdir(parents=True, exist_ok=False)
    # Absolute paths belong to this checkout, even when launched from another directory.
    os.environ["ROBOFINALS_ASSET_ROOT"] = str(ROOT)
    from robofinals_lite.launch import launch, shutdown

    started = time.perf_counter()
    app = launch(headless=True, cameras=False)
    env = None
    try:
        import h5py
        import torch
        import robofinals_lite.env as runtime
        from robofinals_lite.config import WheelEnvCfg
        from .geometry import build_tool

        runtime.configure_sensors = configure_state_only
        runtime.sensor_clock = lambda env: {}
        cfg = WheelEnvCfg()
        if asset_bundle:
            cfg.scene.Scene.spawn.usd_path = str(assets["background"])
            cfg.scene.screw.spawn.usd_path = str(assets["fastener"])
            tool = assets["tool"]
        else:
            calibration, actions = load(candidate)
            tool = build_tool(ROOT / TOOL, output / "calibrated.usd", calibration)
        cfg.scene.tool.spawn.usd_path = str(tool)
        cfg.capacity_profile = "reference"
        cfg.optimize_convex_support = False
        cfg.sim.physics.use_cuda_graph = False
        cfg.randomization_m = 0.0
        cfg.record_diagnostics = True
        cfg.terminations.success = None
        cfg.terminations.failure = None
        env = runtime.WheelEnv(cfg)
        env.render_enabled = False

        def reset_tree(group):
            return {key: reset_tree(value) if isinstance(value, h5py.Group)
                    else torch.as_tensor(value[()], device=env.device)
                    for key, value in group.items()}

        with h5py.File(BASELINE / "reset.h5") as file:
            initial = reset_tree(file["initial_state"])
            reset_kwargs = {"seed": int(file.attrs["seed"]),
                            "is_relative": bool(file.attrs["initial_state_is_relative"])}
        rigid = initial["rigid_object"]
        if asset_bundle:
            for object_key, asset_key in (("tool", "tool"), ("screw", "fastener")):
                target = rigid[object_key]["root_pose"]
                target.copy_(target.new_tensor(poses[asset_key]).expand_as(target))
        else:
            target = rigid["tool"]["root_pose"][..., :3]
            target += target.new_tensor(calibration["tool_offset_m"])
        env.reset_to(initial, **reset_kwargs)
        commands = torch.tensor(actions, device=env.device)
        capture_graph(env, commands[:1], initial, reset_kwargs)
        env.task.measure(env)
        setup_seconds = time.perf_counter() - started
        started = time.perf_counter()
        for step, action in enumerate(commands[:steps], 1):
            _, _, terminated, truncated, _ = env.step(action[None])
            if terminated.any() or truncated.any():
                raise RuntimeError(f"Unexpected reset at control step {step}")
            env.task.measure(env)
            if step % 100 == 0:
                print(f"{step}/{steps} controls", flush=True)
        fields = ("time_s", "tool", "screw", "root", "palm")
        states = [{key: sample[key] for key in fields} for sample in env.task.measured_samples]
        if len(states) != steps + 1:
            raise RuntimeError("Missing replay state samples")
        audit = env.task.validate_episode()
        report = {
            "completed": True, "full_trajectory": steps == CONTROL_STEPS,
            "steps": steps, "control_dt": env.step_dt, "physics_dt": env.physics_dt,
            "actions_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
            "tool_sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
            "validation": audit,
            "setup_s": setup_seconds, "wall_s": time.perf_counter() - started,
        }
        if asset_bundle:
            report["asset_bundle_smoke"] = {
                "manifest_sha256": hashlib.sha256((candidate / "manifest.json").read_bytes()).hexdigest(),
                "assets": {key: str(path.relative_to(candidate)) for key, path in assets.items()},
                "initial_pose_xyzw": poses,
            }
        else:
            report["scene_layer_sha256"] = hashlib.sha256((candidate / "scene.usda").read_bytes()).hexdigest()
            report["tool_scale"] = calibration["tool_scale"]
        (output / "states.json").write_text(json.dumps(states, allow_nan=False) + "\n")
        (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except BaseException:
        (output / "error.txt").write_text(traceback.format_exc())
        shutdown(app, env, failed=True)
        raise
    else:
        shutdown(app, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset-bundle", action="store_true", help="Smoke-test a trusted full-scene bundle.")
    parser.add_argument("--steps", type=int, help="Number of controls to replay. Full-scene smoke defaults to 5.")
    args = parser.parse_args()
    if args.asset_bundle and args.candidate is None:
        parser.error("--asset-bundle requires --candidate")
    steps = args.steps if args.steps is not None else (5 if args.asset_bundle else CONTROL_STEPS)
    maximum = CONTROL_STEPS - int(args.asset_bundle)
    if not 1 <= steps <= maximum:
        parser.error(f"--steps must be in 1..{maximum}")
    candidate = (args.candidate or BASELINE).resolve()
    run(candidate, args.output.resolve(), steps, asset_bundle=args.asset_bundle)


if __name__ == "__main__":
    main()
