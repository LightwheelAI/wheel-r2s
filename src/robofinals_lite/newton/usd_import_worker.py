"""Isolate OpenUSD native parsing from Kit's separate USD binary distribution.

The parent exports its composed stage and an empty, configured ModelBuilder.
Only the import happens here; solver construction, simulation and state views
remain in the normal IsaacLab Newton manager. Pickles are private temporary
files created by this process pair, never user-provided model inputs.
"""

import argparse
import os
import pickle

# Preserve the validated collision decomposition across containers and native
# environments. CoACD/OpenMP can produce different hulls with the same seed
# when the worker count changes. Set this before importing native libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _plain(value):
    import ctypes

    if isinstance(value, (list, tuple, ctypes.Array)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def save_builder(builder, path):
    # MuJoCo schema definitions contain local callbacks and generated ctypes.
    # Recreate those definitions through Newton's public registration method in
    # the receiving process; transfer all imported values without approximation.
    attributes = builder.custom_attributes
    values = {name: _plain(attribute.values) for name, attribute in attributes.items()}
    try:
        builder.custom_attributes = {}
        with open(path, "wb") as stream:
            pickle.dump((builder, values), stream, protocol=5)
    finally:
        builder.custom_attributes = attributes


def load_builder(path):
    import newton

    with open(path, "rb") as stream:
        builder, values = pickle.load(stream)
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    if set(values) != set(builder.custom_attributes):
        raise ValueError("Isolated USD import requires the standard MuJoCo attribute schema")
    for name, value in values.items():
        builder.custom_attributes[name].values = value
    return builder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("builder")
    parser.add_argument("output")
    parser.add_argument("root_path")
    parser.add_argument("--ignore", action="append", default=[])
    args = parser.parse_args()
    from newton._src.usd.schemas import SchemaResolverNewton, SchemaResolverPhysx
    from pxr import Usd, Work

    from .mesh_approximation import patch_newton_mesh_approximation, with_newton_asset_ignore_paths

    Work.SetConcurrencyLimit(1)
    patch_newton_mesh_approximation()
    builder = load_builder(args.builder)
    stage = Usd.Stage.Open(args.stage)
    builder.add_usd(
        stage,
        root_path=args.root_path,
        ignore_paths=with_newton_asset_ignore_paths(args.ignore),
        schema_resolvers=[SchemaResolverNewton(), SchemaResolverPhysx()],
        load_visual_shapes=False,
        hide_collision_shapes=True,
    )
    save_builder(builder, args.output)
    print(
        f"[Newton USD worker] imported {builder.body_count} bodies, {builder.shape_count} shapes",
        flush=True,
    )


if __name__ == "__main__":
    main()
