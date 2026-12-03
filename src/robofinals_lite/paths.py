"""Explicit asset location, independent of the process working directory."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("ROBOFINALS_ASSET_ROOT", Path(__file__).resolve().parents[2])).resolve()


def asset(relative):
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing asset {path}. Run git lfs pull in the repository.")
    with path.open("rb") as stream:
        if stream.read(45).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError(f"Unresolved Git LFS pointer: {path}. Run git lfs pull.")
    return path
