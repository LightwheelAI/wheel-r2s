"""Exact support-query acceleration for the pinned Newton collision pipeline.

The original convex vertices, contact geometry, solver and filter pairs are
unchanged. A certified hull-neighbor search handles unique extrema; bounded
search over every original vertex handles uncertain directions and face ties.
GPU tables are owned by the pipeline for the lifetime of its captured graph.
"""

import itertools

import numpy as np
import warp as wp
from newton import GeoType
from newton._src.geometry.support_function import (
    GenericShapeData,
    SupportMapDataProvider,
    support_map,
    unpack_mesh_ptr,
)
from scipy.spatial import ConvexHull, QhullError


@wp.struct
class _SupportNode:
    lower: wp.vec3
    upper: wp.vec3
    skip: int
    first: int
    count: int


@wp.struct
class _TreeHull:
    mesh: wp.uint64
    root: int
    end: int
    seed_start: int
    seed_count: int


def _build_bvh(model, min_vertices=256):
    pointers = model.shape_source_ptr.numpy()
    types = model.shape_type.numpy()
    meshes = {
        int(pointers[i]): mesh
        for i, mesh in enumerate(model.shape_source)
        if types[i] == int(GeoType.CONVEX_MESH)
        and mesh is not None
        and len(mesh.vertices) >= min_vertices
    }
    nodes = []
    indices = []
    seeds = []
    hulls = []
    for ptr, mesh in sorted(meshes.items()):
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        root = len(nodes)

        def tree(ids):
            n = _SupportNode()
            nodes.append(n)
            v = vertices[ids]
            lo = v.min(axis=0)
            hi = v.max(axis=0)
            n.lower = wp.vec3(*lo)
            n.upper = wp.vec3(*hi)
            n.first = len(indices)
            n.count = 0
            if len(ids) <= 16:
                n.count = len(ids)
                indices.extend(map(int, ids))
            else:
                axis = int(np.argmax(hi - lo))
                order = ids[np.argsort(vertices[ids, axis], kind="stable")]
                mid = len(ids) // 2
                tree(order[:mid])
                tree(order[mid:])
            n.skip = len(nodes)

        tree(np.arange(len(vertices)))
        directions = np.array(
            [d for d in itertools.product((-1.0, 0.0, 1.0), repeat=3) if any(d)], dtype=np.float32
        )
        seed_ids = np.unique(np.argmax(vertices @ directions.T, axis=0))
        h = _TreeHull()
        h.mesh = ptr
        h.root = root
        h.end = len(nodes)
        h.seed_start = len(seeds)
        h.seed_count = len(seed_ids)
        hulls.append(h)
        seeds.extend(map(int, seed_ids))
    device = model.device
    arrays = (
        wp.array(nodes, dtype=_SupportNode, device=device),
        wp.array(indices, dtype=int, device=device),
        wp.array(seeds, dtype=int, device=device),
        wp.array(hulls, dtype=_TreeHull, device=device),
    )
    nptr, iptr, sptr, hptr = [a.ptr for a in arrays]
    nn, ni, ns, nh = [len(a) for a in arrays]

    @wp.func
    def support_bvh(
        geom: GenericShapeData, direction: wp.vec3, data_provider: SupportMapDataProvider
    ) -> wp.vec3:
        if geom.shape_type != GeoType.CONVEX_MESH:
            return support_map(geom, direction, data_provider)
        ptr = unpack_mesh_ptr(geom.auxiliary)
        table = wp.array(ptr=wp.uint64(wp.static(hptr)), shape=(wp.static(nh),), dtype=_TreeHull)
        lo = int(0)
        hi = int(wp.static(nh))
        while lo < hi:
            mid = (lo + hi) // 2
            if table[mid].mesh < ptr:
                lo = mid + 1
            else:
                hi = mid
        if lo >= wp.static(nh):
            return support_map(geom, direction, data_provider)
        hull = table[lo]
        if hull.mesh != ptr:
            return support_map(geom, direction, data_provider)
        tree_nodes = wp.array(
            ptr=wp.uint64(wp.static(nptr)), shape=(wp.static(nn),), dtype=_SupportNode
        )
        point_ids = wp.array(ptr=wp.uint64(wp.static(iptr)), shape=(wp.static(ni),), dtype=int)
        seed_ids = wp.array(ptr=wp.uint64(wp.static(sptr)), shape=(wp.static(ns),), dtype=int)
        mesh = wp.mesh_get(ptr)
        d = wp.cw_mul(direction, geom.scale)
        best = float(-1.0e10)
        best_idx = int(0)
        for j in range(hull.seed_start, hull.seed_start + hull.seed_count):
            idx = seed_ids[j]
            value = wp.dot(mesh.points[idx], d)
            if value > best or (value == best and idx < best_idx):
                best = value
                best_idx = idx
        node_id = hull.root
        while node_id < hull.end:
            node = tree_nodes[node_id]
            corner = wp.vec3(
                node.upper[0] if d[0] >= 0.0 else node.lower[0],
                node.upper[1] if d[1] >= 0.0 else node.lower[1],
                node.upper[2] if d[2] >= 0.0 else node.lower[2],
            )
            products = wp.cw_mul(corner, d)
            upper = wp.dot(corner, d)
            # Conservative guard for FP32 dot roundoff; never prune equal support faces.
            error = (
                1.0e-6 * (wp.abs(products[0]) + wp.abs(products[1]) + wp.abs(products[2])) + 1.0e-20
            )
            if upper + error < best:
                node_id = node.skip
            elif node.count > 0:
                for j in range(node.first, node.first + node.count):
                    idx = point_ids[j]
                    value = wp.dot(mesh.points[idx], d)
                    if value > best or (value == best and idx < best_idx):
                        best = value
                        best_idx = idx
                node_id = node.skip
            else:
                node_id += 1
        return wp.cw_mul(mesh.points[best_idx], geom.scale)

    return (
        support_bvh,
        arrays,
        dict(
            hulls=len(hulls),
            vertices=sum(len(m.vertices) for m in meshes.values()),
            nodes=len(nodes),
        ),
    )


@wp.struct
class _AdjacencyHull:
    mesh: wp.uint64
    base: int
    seed_start: int
    seed_count: int
    extra_start: int
    extra_count: int
    magnitude: wp.vec3


def build_convex_support(model, min_vertices=256):
    fallback, owners, metadata = _build_bvh(model, min_vertices)
    pointers = model.shape_source_ptr.numpy()
    types = model.shape_type.numpy()
    meshes = {
        int(pointers[i]): mesh
        for i, mesh in enumerate(model.shape_source)
        if types[i] == int(GeoType.CONVEX_MESH)
        and mesh is not None
        and len(mesh.vertices) >= min_vertices
    }
    starts = [0]
    neighbors = []
    seeds = []
    extras = []
    tables = []
    quality = []
    directions = np.array(
        [d for d in itertools.product((-1.0, 0.0, 1.0), repeat=3) if any(d)], dtype=np.float64
    )
    for ptr, mesh in sorted(meshes.items()):
        v = np.asarray(mesh.vertices, dtype=np.float32)
        v64 = v.astype(np.float64)
        try:
            hull = ConvexHull(v64)
        except QhullError:
            continue
        # Verify every source point lies in the computed hull, to a tolerance far
        # smaller than the conservative support certificate below. Failed meshes
        # retain the exact original-point BVH search.
        violation = max(
            float((v64[k : k + 256] @ hull.equations[:, :3].T + hull.equations[:, 3]).max())
            for k in range(0, len(v), 256)
        )
        if violation > 1.0e-11:
            continue
        adjacent = [set() for _ in v]
        for tri in hull.simplices:
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                adjacent[a].add(int(b))
                adjacent[b].add(int(a))
        if any(len(adjacent[i]) < 3 for i in hull.vertices):
            continue
        table = _AdjacencyHull()
        table.mesh = ptr
        table.base = len(starts) - 1
        for row in adjacent:
            neighbors.extend(sorted(row))
            starts.append(len(neighbors))
        selected = np.unique(hull.vertices[np.argmax(v64[hull.vertices] @ directions.T, axis=0)])
        table.seed_start = len(seeds)
        table.seed_count = len(selected)
        seeds.extend(map(int, selected))
        excluded = np.setdiff1d(np.arange(len(v)), hull.vertices)
        table.extra_start = len(extras)
        table.extra_count = len(excluded)
        extras.extend(map(int, excluded))
        table.magnitude = wp.vec3(*np.nextafter(np.abs(v).max(0), np.float32(np.inf)))
        tables.append(table)
        quality.append(
            dict(
                vertices=len(v),
                hull_vertices=len(hull.vertices),
                max_hull_violation_m=violation,
                max_degree=max(map(len, adjacent)),
            )
        )
    arrays = (
        wp.array(tables, dtype=_AdjacencyHull, device=model.device),
        wp.array(starts, dtype=int, device=model.device),
        wp.array(neighbors, dtype=int, device=model.device),
        wp.array(seeds, dtype=int, device=model.device),
        wp.array(extras, dtype=int, device=model.device),
    )
    hp, op, np_, sp, ep = [a.ptr for a in arrays]
    nh, no, nn, ns, ne = [len(a) for a in arrays]

    @wp.func
    def support_cert(
        geom: GenericShapeData, direction: wp.vec3, provider: SupportMapDataProvider
    ) -> wp.vec3:
        if geom.shape_type != GeoType.CONVEX_MESH:
            return fallback(geom, direction, provider)
        ptr = unpack_mesh_ptr(geom.auxiliary)
        table = wp.array(ptr=wp.uint64(wp.static(hp)), shape=(wp.static(nh),), dtype=_AdjacencyHull)
        lo = int(0)
        hi = int(wp.static(nh))
        while lo < hi:
            mid = (lo + hi) // 2
            if table[mid].mesh < ptr:
                lo = mid + 1
            else:
                hi = mid
        if lo >= wp.static(nh):
            return fallback(geom, direction, provider)
        h = table[lo]
        if h.mesh != ptr:
            return fallback(geom, direction, provider)
        offsets = wp.array(ptr=wp.uint64(wp.static(op)), shape=(wp.static(no),), dtype=int)
        adjacent = wp.array(ptr=wp.uint64(wp.static(np_)), shape=(wp.static(nn),), dtype=int)
        seed = wp.array(ptr=wp.uint64(wp.static(sp)), shape=(wp.static(ns),), dtype=int)
        extra = wp.array(ptr=wp.uint64(wp.static(ep)), shape=(wp.static(ne),), dtype=int)
        mesh = wp.mesh_get(ptr)
        d = wp.cw_mul(direction, geom.scale)
        idx = seed[h.seed_start]
        best = wp.dot(mesh.points[idx], d)
        for j in range(h.seed_start + 1, h.seed_start + h.seed_count):
            candidate = seed[j]
            value = wp.dot(mesh.points[candidate], d)
            if value > best:
                best = value
                idx = candidate
        converged = bool(False)
        for iteration in range(64):
            next_idx = idx
            for j in range(offsets[h.base + idx], offsets[h.base + idx + 1]):
                candidate = adjacent[j]
                value = wp.dot(mesh.points[candidate], d)
                if value > best:
                    best = value
                    next_idx = candidate
            if next_idx == idx:
                converged = True
                break
            idx = next_idx
        if not converged or not wp.isfinite(best) or best <= -1.0e10:
            return fallback(geom, direction, provider)
        ad = wp.vec3(wp.abs(d[0]), wp.abs(d[1]), wp.abs(d[2]))
        margin = 4.0e-6 * wp.dot(h.magnitude, ad) + 1.0e-10 * wp.length(d) + 1.0e-20
        verified = wp.isfinite(margin)
        # A unique maximum's second-best hull vertex is adjacent. The strict gap
        # exceeds FP32 dot roundoff at both ends, so no nonadjacent vertex can beat
        # or tie the candidate after rounding. Interior/omitted source vertices are
        # checked separately; any face tie falls back to earliest-index exact search.
        for j in range(offsets[h.base + idx], offsets[h.base + idx + 1]):
            if best - wp.dot(mesh.points[adjacent[j]], d) <= margin:
                verified = False
        for j in range(h.extra_start, h.extra_start + h.extra_count):
            if best - wp.dot(mesh.points[extra[j]], d) <= margin:
                verified = False
        if verified:
            return wp.cw_mul(mesh.points[idx], geom.scale)
        return fallback(geom, direction, provider)

    metadata.update(
        certified_hulls=len(tables), adjacency_entries=len(neighbors), hull_quality=quality
    )
    return support_cert, (*owners, *arrays), metadata


def install_convex_support(model, pipeline):
    """Replace only the standard Newton 1.4 convex-contact support function."""
    from newton._src.geometry.narrow_phase import create_narrow_phase_kernel_gjk_mpr
    from newton._src.sim.collide import write_contact

    narrow = pipeline.narrow_phase
    original_module = narrow.narrow_phase_kernel.module.name
    if not original_module.endswith("_write_contact_default_default"):
        raise RuntimeError(f"Unsupported Newton narrow-phase variant: {original_module}")
    support, owners, metadata = build_convex_support(model)
    if metadata["hulls"]:
        narrow.narrow_phase_kernel = create_narrow_phase_kernel_gjk_mpr(
            narrow.external_aabb, write_contact, support_func=support
        )
        # Constants in the specialized Warp function reference these arrays.
        # Keep ownership explicit until the collision pipeline is destroyed.
        narrow._robofinals_support_arrays = owners
    return dict(enabled=bool(metadata["hulls"]), original_kernel=original_module, **metadata)
