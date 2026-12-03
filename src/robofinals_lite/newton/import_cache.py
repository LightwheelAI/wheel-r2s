"""Content-addressed, private cache for the isolated Newton USD import."""

import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import shutil
import tempfile
from pathlib import Path

log = logging.getLogger(__name__)


def import_cache_path(stage_file, builder_file, root_path, ignore_paths):
    """Include the composed geometry, drives, import code and binary versions.

    Exporting the composed stage happens before this call, so changing an asset,
    authored physics setting, or sensor/scene layout invalidates the cache.
    The private cache is generated locally; downloaded pickles are not inputs.
    """
    setting = os.environ.get("ROBOFINALS_IMPORT_CACHE", "")
    if setting.lower() == "off":
        return None
    directory = Path(setting) if setting else Path.home() / ".cache/robofinals/newton-import-v1"
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        info = directory.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            log.warning("USD import cache must be private and owned by this user: %s", directory)
            return None
    except OSError as error:
        log.warning("USD import cache unavailable: %s", error)
        return None
    versions = {"python": platform.python_version()}
    for name in (
        "isaaclab",
        "isaaclab-newton",
        "newton",
        "warp-lang",
        "usd-core",
        "coacd",
        "numpy",
        "mujoco",
        "newton-usd-schemas",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    digest = hashlib.sha256(
        json.dumps(
            {
                "versions": versions,
                "root": root_path,
                "ignore": sorted(ignore_paths),
            },
            sort_keys=True,
        ).encode()
    )
    directory_source = Path(__file__).parent
    import_sources = [
        directory_source / name
        for name in (
            "import_cache.py",
            "importer.py",
            "usd_import_worker.py",
            "mesh_approximation.py",
            "actuator_drives.py",
            "config.py",
        )
    ]
    for path in (Path(stage_file), Path(builder_file), *import_sources):
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        digest.update(b"\0")
    return directory / (digest.hexdigest() + ".pickle")


def publish_import_cache(source, destination):
    """Atomic publication also supports concurrent workers importing one scene."""
    if destination is None:
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            with open(source, "rb") as imported:
                shutil.copyfileobj(imported, stream)
        temporary.replace(destination)
    except OSError as error:
        log.warning("Could not save USD import cache: %s", error)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
