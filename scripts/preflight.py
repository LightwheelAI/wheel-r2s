"""Check the pinned simulation profile, CUDA convolution and LFS assets."""

import argparse
import hashlib
import json
from importlib import metadata
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    expected = {
        "isaaclab": "3.0.0b2",
        "isaacsim": "6.0.1.0",
        "isaacsim-example": "6.0.1.0",
        "isaacsim-test": "6.0.1.0",
        "newton": "1.4.0",
        "warp-lang": "1.17.0",
        "mujoco": "3.10.0",
        "mujoco-warp": "3.10.0.3",
        "newton-usd-schemas": "0.4.1",
        "torch": "2.10.0+cu128",
        "onnxruntime": "1.27.0",
        "coacd": "1.0.7",
    }
    versions = {name: metadata.version(name) for name in expected}
    mismatches = {
        name: (expected[name], actual)
        for name, actual in versions.items()
        if actual != expected[name]
    }
    if mismatches:
        raise RuntimeError(f"Unsupported runtime versions (expected, actual): {mismatches}")
    from robofinals_lite.paths import asset

    manifest = json.loads(asset("assets/manifest.json").read_text())
    for item in manifest["files"]:
        path = asset(item["path"])
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise RuntimeError(f"Asset checksum mismatch: {path}")
    result = dict(
        passed=True,
        versions=versions,
        verified_asset_files=len(manifest["files"]),
        gpu_checked=False,
    )
    if not args.skip_gpu:
        import torch

        assert torch.cuda.is_available(), "CUDA GPU unavailable"
        model = torch.nn.Conv2d(3, 8, 3, stride=4).cuda()
        model(torch.rand(1, 3, 240, 320, device="cuda")).sum().backward()
        torch.cuda.synchronize()
        result.update(
            gpu_checked=True,
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            convolution_forward_backward=True,
        )
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
