"""Per-world image sample-and-hold independent of the tiled render buffer."""

import torch


class ImageSampleHold:
    """Only publish a frame when that world's sensor clock advances or resets.

    Isaac Lab 3.0 beta2 renders the full camera batch on a partial reset, even
    though it updates timestamps only for the selected worlds. Own the published
    pixels so an untouched world's frame cannot silently acquire a stale stamp.
    """

    def __init__(self, frames, capture_time):
        self.frames = frames.clone()
        self.capture_time = capture_time.clone()
        self.valid = torch.ones_like(capture_time, dtype=torch.bool)

    def reset(self, env_ids):
        self.valid[env_ids] = False

    def sample(self, frames, capture_time, *, copy=True):
        fresh = (~self.valid) | (capture_time != self.capture_time)
        torch.where(fresh[:, None, None, None], frames, self.frames, out=self.frames)
        self.capture_time.copy_(capture_time)
        self.valid.fill_(True)
        # Observations must remain stable after the next physics/render step.
        return self.frames.clone() if copy else self.frames
