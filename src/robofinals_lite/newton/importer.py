# Copyright 2025-2026 Lightwheel Team
# SPDX-License-Identifier: Apache-2.0
"""Required Isaac Lab 3 beta2 / Newton 1.4 USD import integration only."""

from __future__ import annotations

import os
from pathlib import Path


def _newton_trace_enabled():
    return False


def _pin_pxr_work_threads(limit: int = 1) -> None:
    """Re-apply OpenUSD single-thread mode right before USD physics import."""
    value = str(int(limit))
    os.environ["PXR_WORK_THREAD_LIMIT"] = value
    os.putenv("PXR_WORK_THREAD_LIMIT", value)
    try:
        from pxr import Work

        Work.SetConcurrencyLimit(int(limit))
    except ImportError:
        pass


def _isaaclab_newton_env_paths(stage) -> list[tuple[int, str]]:
    """Isaac Lab places env roots at ``/World/envs/env_N`` (not ``/World/Env_N``)."""
    import re

    env_pattern = re.compile(r"^[Ee]nv_(\d+)$")
    world_prim = stage.GetPrimAtPath("/World")
    env_paths: list[tuple[int, str]] = []
    if not world_prim or not world_prim.IsValid():
        return env_paths

    search_roots = [world_prim]
    envs_prim = world_prim.GetChild("envs")
    if envs_prim and envs_prim.IsValid():
        search_roots.append(envs_prim)

    for parent in search_roots:
        for child in parent.GetChildren():
            match = env_pattern.match(child.GetName())
            if match:
                env_paths.append((int(match.group(1)), child.GetPath().pathString))
    env_paths.sort(key=lambda item: item[0])
    return env_paths


def export_prototype_stage(stage, filename, env_paths, proto_path):
    """Export a shadow composition, leaving the live scene untouched.

    The worker imports only proto_path. Other cloned worlds and Kit's viewport
    roots cannot contribute to that model; flattening them wastes startup work
    and lets transient renderer settings invalidate a physical-model cache.
    Global materials/fixtures and the original session opinions remain present.
    """
    from pxr import Sdf, Usd

    session = Sdf.Layer.CreateAnonymous("newton-export.usda")
    session.subLayerPaths = [stage.GetSessionLayer().identifier]
    shadow = Usd.Stage.Open(stage.GetRootLayer(), session)
    shadow.SetEditTarget(session)
    excluded = [path for _, path in env_paths if path != proto_path]
    excluded.extend(
        str(prim.GetPath())
        for prim in shadow.GetPseudoRoot().GetChildren()
        if prim.GetName() == "Render" or prim.GetName().startswith("OmniverseKit_")
    )
    for path in excluded:
        shadow.GetPrimAtPath(path).SetActive(False)
    shadow.Export(str(filename), addSourceFileComment=False)


def _newton_builder_from_env_paths(cls, stage, up_axis, env_paths: list[tuple[int, str]]) -> None:
    """Upstream env-scoped Newton builder path (shared roots + per-env prototype)."""
    import warp as wp
    from isaaclab.physics import PhysicsManager
    from isaaclab_newton.physics.newton_manager import NewtonManager
    from newton import solvers
    from newton._src.usd.schemas import SchemaResolverNewton, SchemaResolverPhysx
    from pxr import UsdGeom

    trace = _newton_trace_enabled()
    if trace:
        print(f"[Newton] instantiate builder begin envs={len(env_paths)}", flush=True)
    builder = cls.create_builder(up_axis=up_axis)
    schema_resolvers = [SchemaResolverNewton(), SchemaResolverPhysx()]

    # Newton forwards exact paths to USD's native physics parser; regex-only
    # exclusions would still parse the background and can stall on fixtures.
    physics_ignore_paths = [
        pattern.replace("{ENV_REGEX_NS}", env_path)
        for pattern in getattr(PhysicsManager._cfg, "usd_ignore_paths", ())
        for _, env_path in env_paths
    ]
    ignore_paths = [path for _, path in env_paths] + physics_ignore_paths

    # Robot profiles may author last-mile USD properties before model import.
    for hook in getattr(cls, "_robofinals_prebuild_hooks", ()):
        hook(stage, env_paths)

    if trace:
        print("[Newton] add global USD begin", flush=True)
    builder.add_usd(stage, ignore_paths=ignore_paths, schema_resolvers=schema_resolvers)
    if trace:
        print(
            f"[Newton] add global USD complete bodies={builder.body_count} shapes={builder.shape_count}",
            flush=True,
        )

    _, proto_path = env_paths[0]
    proto = cls.create_builder(up_axis=up_axis)
    # Register MuJoCo custom attributes (gravcomp, condim, …) on the prototype builder
    # before add_usd so that mjc:* USD attributes are read into the model.
    # Mirrors newton_replicate.py:85 — without this, mjc:gravcomp written by the spawn
    # cfg is silently ignored and body_gravcomp stays empty in the compiled MuJoCo model.
    solvers.SolverMuJoCo.register_custom_attributes(proto)
    if trace:
        print(f"[Newton] add prototype USD begin path={proto_path}", flush=True)
    if getattr(PhysicsManager._cfg, "isolated_usd_import", False):
        import subprocess
        import sys
        import tempfile

        from .import_cache import import_cache_path, publish_import_cache
        from .usd_import_worker import load_builder, save_builder

        with tempfile.TemporaryDirectory(prefix="robofinals-usd-import-") as workdir:
            stage_file = str(Path(workdir) / "scene.usdc")
            builder_file = str(Path(workdir) / "builder.pickle")
            output_file = str(Path(workdir) / "imported.pickle")
            export_prototype_stage(stage, stage_file, env_paths, proto_path)
            save_builder(proto, builder_file)
            cached = import_cache_path(stage_file, builder_file, proto_path, physics_ignore_paths)
            command = [
                sys.executable,
                "-m",
                "robofinals_lite.newton.usd_import_worker",
                stage_file,
                builder_file,
                output_file,
                proto_path,
            ]
            for path in physics_ignore_paths:
                command.extend(["--ignore", path])
            if cached is not None and cached.is_file():
                try:
                    proto = load_builder(cached)
                    print(f"[Newton USD cache] hit {cached.name}", flush=True)
                except Exception as error:
                    print(f"[Newton USD cache] invalid entry; rebuilding: {error}", flush=True)
                    cached.unlink(missing_ok=True)
            if cached is None or not cached.is_file():
                subprocess.run(command, check=True, timeout=300)
                proto = load_builder(output_file)
                publish_import_cache(output_file, cached)
                if cached is not None:
                    print(f"[Newton USD cache] stored {cached.name}", flush=True)
    else:
        proto.add_usd(
            stage,
            root_path=proto_path,
            ignore_paths=physics_ignore_paths,
            schema_resolvers=schema_resolvers,
        )
    if trace:
        print(
            f"[Newton] add prototype USD complete bodies={proto.body_count} shapes={proto.shape_count}",
            flush=True,
        )

    global_sites, proto_sites, world_sites = cls._cl_inject_sites(builder, {proto_path: proto})
    global_site_map: dict[str, tuple[int, None]] = {
        label: (idx, None) for label, idx in global_sites.items()
    }
    num_worlds = len(env_paths)
    local_site_map: dict[str, list[list[int]]] = {}
    site_entries = proto_sites.get(id(proto), {})
    world_xforms: list[wp.transform] = []

    xform_cache = UsdGeom.XformCache()
    proto_world = xform_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(proto_path))
    proto_pos, proto_rot = proto_world.ExtractTranslation(), proto_world.ExtractRotationQuat()
    proto_xform_inverse = wp.transform_inverse(
        wp.transform(tuple(proto_pos), (*proto_rot.GetImaginary(), proto_rot.GetReal()))
    )
    label_attrs = ("body_label", "articulation_label", "joint_label", "shape_label")
    for col, (_, env_path) in enumerate(env_paths):
        builder.begin_world()
        offset = builder.shape_count
        world_xform = xform_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(env_path))
        translation = world_xform.ExtractTranslation()
        rotation = world_xform.ExtractRotationQuat()
        pos = (translation[0], translation[1], translation[2])
        quat = (
            rotation.GetImaginary()[0],
            rotation.GetImaginary()[1],
            rotation.GetImaginary()[2],
            rotation.GetReal(),
        )
        env_xform = wp.transform(pos, quat)
        world_xforms.append(env_xform)
        # USD imports the prototype in world coordinates. Compose only the
        # relative environment transform; the absolute offset would be applied
        # twice to static fixtures (dynamic bodies are later reset by IsaacLab).
        relative_xform = wp.transform_multiply(env_xform, proto_xform_inverse)
        starts = {name: len(getattr(builder, name)) for name in label_attrs}
        builder.add_builder(proto, xform=relative_xform)
        if env_path != proto_path:
            for name, start in starts.items():
                labels = getattr(builder, name)
                for index in range(start, len(labels)):
                    labels[index] = labels[index].replace(proto_path, env_path, 1)
        for label, xform in world_sites.items():
            if label not in local_site_map:
                local_site_map[label] = [[] for _ in range(num_worlds)]
            site_idx = builder.add_site(
                body=-1, xform=wp.transform_multiply(env_xform, xform), label=label
            )
            local_site_map[label][col].append(site_idx)
        for label, proto_shape_indices in site_entries.items():
            if label not in local_site_map:
                local_site_map[label] = [[] for _ in range(num_worlds)]
            for proto_shape_idx in proto_shape_indices:
                local_site_map[label][col].append(offset + proto_shape_idx)
        builder.end_world()

    NewtonManager._cl_site_index_map = {
        **global_site_map,
        **{label: (None, per_world) for label, per_world in local_site_map.items()},
    }
    NewtonManager._world_xforms = world_xforms
    NewtonManager._num_envs = len(env_paths)
    cls.set_builder(builder)
    if trace:
        print(
            f"[Newton] instantiate builder complete bodies={builder.body_count} shapes={builder.shape_count}",
            flush=True,
        )


def patch_newton_manager_isaaclab_env_layout() -> None:
    """Route Newton import through ``/World/envs/env_N`` instead of flat full-stage load."""
    try:
        from isaaclab.sim.utils.stage import get_current_stage
        from isaaclab_newton.physics.newton_manager import NewtonManager
        from pxr import UsdGeom
    except ImportError:
        return

    if getattr(NewtonManager, "_robofinals_isaaclab_env_patch", False):
        return

    original_instantiate = NewtonManager.instantiate_builder_from_stage.__func__

    @classmethod
    def instantiate_builder_from_stage_patched(cls):
        stage = get_current_stage()
        env_paths = _isaaclab_newton_env_paths(stage)
        if env_paths:
            up_axis = UsdGeom.GetStageUpAxis(stage)
            _newton_builder_from_env_paths(cls, stage, up_axis, env_paths)
            return
        return original_instantiate(cls)

    NewtonManager.instantiate_builder_from_stage = instantiate_builder_from_stage_patched
    NewtonManager._robofinals_isaaclab_env_patch = True


def patch_newton_model_builder_add_usd() -> None:
    """Default Newton stage import to skip visual meshes (Kit renders via RTX)."""
    try:
        from newton import ModelBuilder
    except ImportError:
        return
    from robofinals_lite.newton.mesh_approximation import (
        with_newton_asset_ignore_paths,
    )

    if getattr(ModelBuilder, "_robofinals_add_usd_patch", False):
        return

    original_add_usd = ModelBuilder.add_usd

    def add_usd_patched(self, *args, **kwargs):
        _pin_pxr_work_threads(1)
        kwargs.setdefault("load_visual_shapes", False)
        kwargs.setdefault("hide_collision_shapes", True)
        kwargs["ignore_paths"] = with_newton_asset_ignore_paths(kwargs.get("ignore_paths"))
        return original_add_usd(self, *args, **kwargs)

    ModelBuilder.add_usd = add_usd_patched
    ModelBuilder._robofinals_add_usd_patch = True
