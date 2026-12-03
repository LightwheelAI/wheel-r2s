"""One IMU integration kernel instead of many tiny GPU tensor launches."""

import warp as wp

# Preserve the original float32 yaw-rate operations and float64 accumulator.
# FMA contraction would change rounding compared with separate Torch kernels.
wp.set_module_options({"enable_backward": False, "fuse_fp": False, "fast_math": False})


@wp.kernel
def integrate_heading(
    gravity: wp.array2d(dtype=wp.float32),
    gyro: wp.array2d(dtype=wp.float32),
    heading: wp.array(dtype=wp.float64),
    previous_rate: wp.array(dtype=wp.float64),
    valid: wp.array(dtype=wp.bool),
    half_dt: wp.float64,
):
    i = wp.tid()
    gy, gz = gravity[i, 1], gravity[i, 2]
    denominator = wp.max(gy * gy + gz * gz, wp.float32(0.01))
    rate = wp.float64(-(gy * gyro[i, 1] + gz * gyro[i, 2]) / denominator)
    if valid[i]:
        heading[i] = heading[i] + (previous_rate[i] + rate) * half_dt
    previous_rate[i] = rate
    valid[i] = True
