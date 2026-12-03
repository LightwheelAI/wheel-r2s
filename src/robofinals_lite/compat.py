"""Isaac Lab 3 runtime buffer views; all runtime quaternions are XYZW."""

import numpy as np
import torch
import warp as wp


def as_torch(value):
    if isinstance(value, torch.Tensor):
        return value
    view = getattr(value, "torch", None)
    return view if view is not None else wp.to_torch(value)


def sim_quat_raw_to_xyzw_np(value):
    return np.asarray(value)
