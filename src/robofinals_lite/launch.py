"""Launch before importing environment or sensor modules."""

import os
import sys
import tempfile
from importlib import metadata
from pathlib import Path


def _minimal_gui_experience():
    """Add a visible viewport to the pinned camera experience, preserving its settings."""
    apps = Path(metadata.distribution("isaaclab").locate_file("isaaclab/apps"))
    source = (apps / "isaaclab.python.headless.rendering.kit").read_text()
    dependencies = "\n".join(
        f'"{name}" = {{}}'
        for name in (
            "omni.kit.window.toolbar",
            "omni.kit.mainwindow",
            "omni.kit.viewport.window",
            "omni.kit.viewport.menubar.camera",
            "omni.kit.viewport.menubar.display",
        )
    )
    source = source.replace("[dependencies]", f"[dependencies]\n{dependencies}", 1)
    source = source.replace("${app}", str(apps))
    directory = tempfile.TemporaryDirectory(prefix="robofinals-gui-")
    experience = Path(directory.name) / "robofinals.gui.kit"
    experience.write_text(source)
    return directory, str(experience)


def launch(*, headless=True, cameras=True, device="cuda:0"):
    os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
    from isaaclab.app import AppLauncher

    AppLauncher._SIM_APP_CFG_TYPES.setdefault("limit_cpu_threads", [int])
    gui_directory = None
    options = {}
    if not headless:
        gui_directory, options["experience"] = _minimal_gui_experience()
    app = AppLauncher(
        headless=headless,
        enable_cameras=cameras,
        visualizer=["kit"] if cameras or not headless else [],
        device=device,
        limit_cpu_threads=4,
        kit_args='--/app/extensions/excluded=["omni.warp.core","omni.usd.config"]',
        **options,
    ).app
    # Keep the generated experience available for the lifetime of Kit.
    app._robofinals_gui_directory = gui_directory
    return app


def shutdown(app, env=None, *, failed=False):
    """Preserve CLI failures even when Kit fast shutdown terminates with zero."""
    try:
        if env is not None:
            env.close()
    finally:
        if failed:
            # Kit's fast shutdown may call _exit(0), replacing an active Python
            # exception. Flush the saved traceback before terminating explicitly.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        app.close()
        directory = getattr(app, "_robofinals_gui_directory", None)
        if directory is not None:
            directory.cleanup()
