"""Fused per-world reward/acceptance measurements; SI units, XYZW quaternions.

The scalar SciPy implementation remains the independent regression oracle.
Double precision preserves its numerical boundary; no thresholds are relaxed.
"""

import warp as wp

wp.set_module_options({"enable_backward": False, "fuse_fp": False, "fast_math": False})


@wp.func
def qnorm(q: wp.vec4d):
    return q / wp.length(q)


@wp.func
def qinv(q: wp.vec4d):
    return wp.vec4d(-q[0], -q[1], -q[2], q[3])


@wp.func
def qmul(a: wp.vec4d, b: wp.vec4d):
    av = wp.vec3d(a[0], a[1], a[2])
    bv = wp.vec3d(b[0], b[1], b[2])
    v = a[3] * bv + b[3] * av + wp.cross(av, bv)
    return qnorm(wp.vec4d(v[0], v[1], v[2], a[3] * b[3] - wp.dot(av, bv)))


@wp.func
def rotate(q: wp.vec4d, v: wp.vec3d):
    u = wp.vec3d(q[0], q[1], q[2])
    # Matches the normalized quaternion rotation used by scipy Rotation.apply.
    return (q[3] * q[3] - wp.dot(u, u)) * v + wp.float64(2.0) * (
        wp.dot(u, v) * u + q[3] * wp.cross(u, v)
    )


@wp.func
def angle(a: wp.vec4d, b: wp.vec4d):
    q = qmul(qinv(a), b)
    return wp.float64(2.0) * wp.atan2(wp.length(wp.vec3d(q[0], q[1], q[2])), wp.abs(q[3]))


@wp.func
def wrap(x: wp.float64):
    pi = wp.float64(3.141592653589793)
    return x - wp.floor((x + pi) / (wp.float64(2.0) * pi)) * (wp.float64(2.0) * pi)


@wp.func
def position(a: wp.array2d(dtype=wp.float32), i: int):
    return wp.vec3d(wp.float64(a[i, 0]), wp.float64(a[i, 1]), wp.float64(a[i, 2]))


@wp.func
def quaternion(a: wp.array2d(dtype=wp.float32), i: int):
    return qnorm(
        wp.vec4d(wp.float64(a[i, 3]), wp.float64(a[i, 4]), wp.float64(a[i, 5]), wp.float64(a[i, 6]))
    )


@wp.func
def body_position(a: wp.array3d(dtype=wp.float32), i: int, j: int):
    return wp.vec3d(wp.float64(a[i, j, 0]), wp.float64(a[i, j, 1]), wp.float64(a[i, j, 2]))


@wp.func
def body_quaternion(a: wp.array3d(dtype=wp.float32), i: int, j: int):
    return qnorm(
        wp.vec4d(
            wp.float64(a[i, j, 3]),
            wp.float64(a[i, j, 4]),
            wp.float64(a[i, j, 5]),
            wp.float64(a[i, j, 6]),
        )
    )


@wp.func
def valid_pose(a: wp.array2d(dtype=wp.float32), i: int):
    valid = True
    norm = wp.float64(0.0)
    for j in range(7):
        valid = valid and wp.isfinite(a[i, j])
        if j >= 3:
            norm += wp.float64(a[i, j]) * wp.float64(a[i, j])
    return valid and norm > wp.float64(0.0)


@wp.func
def valid_body_pose(a: wp.array3d(dtype=wp.float32), i: int, b: int):
    valid = True
    norm = wp.float64(0.0)
    for j in range(7):
        valid = valid and wp.isfinite(a[i, b, j])
        if j >= 3:
            norm += wp.float64(a[i, b, j]) * wp.float64(a[i, b, j])
    return valid and norm > wp.float64(0.0)


@wp.kernel
def update_progress(
    root: wp.array2d(dtype=wp.float32),
    bodies: wp.array3d(dtype=wp.float32),
    tool: wp.array2d(dtype=wp.float32),
    screw: wp.array2d(dtype=wp.float32),
    forces: wp.array3d(dtype=wp.float32),
    commands: wp.array2d(dtype=wp.float32),
    left_foot: int,
    right_foot: int,
    palm_id: int,
    active: wp.array(dtype=wp.bool),
    state: wp.array2d(dtype=wp.float64),
    values: wp.array2d(dtype=wp.float32),
    checks: wp.array2d(dtype=wp.bool),
):
    i = wp.tid()
    if not active[i]:
        return
    if not (
        valid_pose(root, i)
        and valid_pose(tool, i)
        and valid_pose(screw, i)
        and valid_body_pose(bodies, i, left_foot)
        and valid_body_pose(bodies, i, right_foot)
        and valid_body_pose(bodies, i, palm_id)
    ):
        # Preserve the scalar oracle's rejection of malformed rotations and
        # let EpisodeLedger raise before a corrupt state enters an RL rollout.
        values[i, 0] = wp.float32(wp.nan)
        values[i, 1] = wp.float32(0.0)
        values[i, 2] = wp.float32(1.0)
        for k in range(12):
            checks[i, k] = False
        return
    rad2deg = wp.float64(57.29577951308232)
    rp, rq = position(root, i), quaternion(root, i)
    tp, tq = position(tool, i), quaternion(tool, i)
    sp, sq = position(screw, i), quaternion(screw, i)
    pp, pq = body_position(bodies, i, palm_id), body_quaternion(bodies, i, palm_id)
    x, y, z, w = rq[0], rq[1], rq[2], rq[3]
    roll = wp.atan2(
        wp.float64(2.0) * (w * x + y * z), wp.float64(1.0) - wp.float64(2.0) * (x * x + y * y)
    )
    pitch = wp.asin(wp.clamp(wp.float64(2.0) * (w * y - z * x), wp.float64(-1.0), wp.float64(1.0)))
    yaw = wp.atan2(
        wp.float64(2.0) * (w * z + x * y), wp.float64(1.0) - wp.float64(2.0) * (y * y + z * z)
    )
    tilt = wp.sqrt(roll * roll + pitch * pitch)
    delta = tp + rotate(tq, wp.vec3d(0.0036, 0.0, 0.0)) - sp - rotate(sq, wp.vec3d(0.014, 0.0, 0.0))
    separation = wp.length(delta)
    axis = rotate(sq, wp.vec3d(1.0, 0.0, 0.0))
    clearance = wp.dot(delta, axis)
    grip_world = tp + rotate(tq, wp.vec3d(0.165, -0.1425, 0.0))
    grip = rotate(qinv(pq), grip_world - pp)
    relative = qmul(qinv(pq), tq)
    sole = wp.float64(1.0e10)
    for foot in range(2):
        j = left_foot
        if foot == 1:
            j = right_foot
        fp, fq = body_position(bodies, i, j), body_quaternion(bodies, i, j)
        for k in range(4):
            center = wp.vec3d(-0.05, 0.025, -0.03)
            if k == 1:
                center = wp.vec3d(-0.05, -0.025, -0.03)
            elif k == 2:
                center = wp.vec3d(0.12, 0.03, -0.03)
            elif k == 3:
                center = wp.vec3d(0.12, -0.03, -0.03)
            point = fp + rotate(fq, center)
            sole = wp.min(sole, point[2] - wp.float64(0.005))

    if state[i, 40] == wp.float64(0.0):
        state[i, 0] = tp[2]
        for k in range(7):
            state[i, 1 + k] = wp.float64(screw[i, k])
        state[i, 21] = rp[2]
        state[i, 23] = sole
        state[i, 29] = yaw
        state[i, 30] = separation
        state[i, 37] = wp.float64(-1.0)
        state[i, 40] = wp.float64(1.0)
    state[i, 21] = wp.min(state[i, 21], rp[2])
    state[i, 22] = wp.max(state[i, 22], tilt)
    state[i, 23] = wp.min(state[i, 23], sole)
    if state[i, 38] == wp.float64(0.0) and tp[2] - state[i, 0] > wp.float64(0.08):
        state[i, 38] = wp.float64(1.0)
        state[i, 8] = rp[0]
        state[i, 9] = rp[1]
        for k in range(3):
            state[i, 10 + k] = grip[k]
        for k in range(4):
            state[i, 13 + k] = relative[k]
        for k in range(7):
            state[i, 1 + k] = wp.float64(screw[i, k])
        state[i, 29] = yaw
        state[i, 30] = separation
    picked = state[i, 38] > wp.float64(0.0)
    if picked:
        ref_grip = wp.vec3d(state[i, 10], state[i, 11], state[i, 12])
        ref_quat = wp.vec4d(state[i, 13], state[i, 14], state[i, 15], state[i, 16])
        state[i, 24] = wp.max(state[i, 24], wp.length(grip - ref_grip))
        state[i, 26] = wp.max(state[i, 26], rad2deg * angle(ref_quat, relative))
        state[i, 28] += wrap(yaw - state[i, 29])
        state[i, 29] = yaw
        dx, dy = rp[0] - state[i, 8], rp[1] - state[i, 9]
        state[i, 27] = wp.max(state[i, 27], wp.sqrt(dx * dx + dy * dy))
        state[i, 30] = wp.min(state[i, 30], separation)
        if separation < wp.float64(0.03):
            target = wp.atan2(-axis[1], -axis[0])
            state[i, 37] = wp.max(state[i, 37], rad2deg * wp.abs(wrap(yaw - target)))
        cmd = wp.vec3d(
            wp.float64(commands[i, 0]), wp.float64(commands[i, 1]), wp.float64(commands[i, 2])
        )
        if wp.length(cmd) > wp.float64(0.05):
            first_motion = state[i, 39] == wp.float64(0.0)
            if first_motion:
                state[i, 39] = wp.float64(1.0)
                for k in range(4):
                    state[i, 17 + k] = relative[k]
            for foot in range(2):
                j = left_foot
                if foot == 1:
                    j = right_foot
                height = wp.float64(bodies[i, j, 2])
                if first_motion:
                    state[i, 31 + foot] = height
                    state[i, 33 + foot] = height
                state[i, 31 + foot] = wp.min(state[i, 31 + foot], height)
                state[i, 33 + foot] = wp.max(state[i, 33 + foot], height)
                if forces[i, foot, 2] > wp.float32(30.0) and forces[i, 1 - foot, 2] <= wp.float32(
                    30.0
                ):
                    state[i, 35 + foot] += wp.float64(1.0)
        if state[i, 39] > wp.float64(0.0):
            ref_quat = wp.vec4d(state[i, 17], state[i, 18], state[i, 19], state[i, 20])
            state[i, 25] = wp.max(state[i, 25], rad2deg * angle(ref_quat, relative))

    # Screw angle, pitch residual, lateral movement and tilt about its baseline.
    baseline = wp.vec3d(state[i, 1], state[i, 2], state[i, 3])
    bq = qnorm(wp.vec4d(state[i, 4], state[i, 5], state[i, 6], state[i, 7]))
    q = qmul(qinv(bq), sq)
    if q[3] < wp.float64(0.0):
        q = -q
    vector = wp.vec3d(q[0], q[1], q[2])
    sine = wp.length(vector)
    scale = wp.float64(2.0)
    if sine > wp.float64(1.0e-12):
        scale = wp.float64(2.0) * wp.atan2(sine, q[3]) / sine
    rotvec = vector * scale
    displacement = rotate(qinv(bq), sp - baseline)
    degrees = rotvec[0] * rad2deg
    residual = displacement[0] - rotvec[0] * wp.float64(0.0015 / (2.0 * 3.141592653589793))
    lateral = wp.sqrt(displacement[1] * displacement[1] + displacement[2] * displacement[2])
    screw_tilt = wp.sqrt(rotvec[1] * rotvec[1] + rotvec[2] * rotvec[2]) * rad2deg
    screw_pass = (
        degrees >= wp.float64(-35.0)
        and degrees <= wp.float64(-25.0)
        and wp.abs(residual) < wp.float64(0.0001)
        and lateral < wp.float64(0.0005)
        and screw_tilt < wp.float64(3.0)
    )
    failure = (
        state[i, 21] <= wp.float64(0.6)
        or state[i, 22] >= wp.float64(0.35)
        or state[i, 23] <= wp.float64(-0.01)
        or tp[2] < wp.float64(0.3)
        or state[i, 24] >= wp.float64(0.02)
        or (state[i, 39] > wp.float64(0.0) and state[i, 25] >= wp.float64(15.0))
    )
    checks[i, 0] = state[i, 21] > wp.float64(0.6) and state[i, 22] < wp.float64(0.35)
    checks[i, 1] = state[i, 23] > wp.float64(-0.01)
    checks[i, 2] = picked
    checks[i, 3] = state[i, 27] > wp.float64(0.15)
    checks[i, 4] = state[i, 33] - state[i, 31] > wp.float64(0.02) and state[i, 34] - state[
        i, 32
    ] > wp.float64(0.02)
    checks[i, 5] = state[i, 35] > wp.float64(5.0) and state[i, 36] > wp.float64(5.0)
    checks[i, 6] = state[i, 24] < wp.float64(0.02)
    checks[i, 7] = state[i, 25] < wp.float64(15.0)
    checks[i, 8] = state[i, 30] < wp.float64(0.004)
    checks[i, 9] = screw_pass
    checks[i, 10] = clearance > wp.float64(0.04)
    checks[i, 11] = state[i, 37] >= wp.float64(0.0) and state[i, 37] <= wp.float64(15.0)
    candidate = not failure
    for k in range(12):
        candidate = candidate and checks[i, k]
    reach = wp.exp(-wp.length(grip_world - pp) / wp.float64(0.15))
    lifted = wp.clamp((tp[2] - state[i, 0]) / wp.float64(0.08), wp.float64(0.0), wp.float64(1.0))
    carry = wp.clamp(state[i, 27] / wp.float64(0.15), wp.float64(0.0), wp.float64(1.0))
    aligned, turned, withdrawn = wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)
    if picked:
        aligned = wp.exp(-separation / wp.float64(0.08))
    if state[i, 30] < wp.float64(0.004):
        turned = wp.clamp(-degrees / wp.float64(32.0), wp.float64(0.0), wp.float64(1.0))
    if turned >= wp.float64(25.0 / 32.0):
        withdrawn = wp.clamp(
            (clearance - wp.float64(0.005)) / wp.float64(0.04), wp.float64(0.0), wp.float64(1.0)
        )
    values[i, 0] = wp.float32(
        wp.float64(0.1) * reach
        + wp.float64(0.15) * lifted
        + wp.float64(0.15) * carry
        + wp.float64(0.15) * aligned
        + wp.float64(0.2) * turned
        + wp.float64(0.25) * withdrawn
    )
    values[i, 1] = wp.float32(0.0)
    values[i, 2] = wp.float32(0.0)
    if candidate:
        values[i, 1] = wp.float32(1.0)
    if failure:
        values[i, 2] = wp.float32(1.0)
    state[i, 41] = separation
    state[i, 42] = clearance
    state[i, 43] = tp[2]
    state[i, 44] = degrees
    state[i, 45] = displacement[0]
    state[i, 46] = lateral
    state[i, 47] = residual
    state[i, 48] = screw_tilt
    state[i, 49] = wp.float64(0.0)
    if screw_pass:
        state[i, 49] = wp.float64(1.0)
