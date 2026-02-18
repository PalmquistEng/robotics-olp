"""Apply Panda3D/OpenGL PRC before ShowBase is imported."""

from __future__ import annotations

from robotics_olp.app.config.models import ViewerConfig


def init_graphics(
    config: ViewerConfig,
    *,
    embedded: bool = False,
    offscreen: bool = False,
) -> None:
    from panda3d.core import loadPrcFileData

    loadPrcFileData("", "notify-level error")

    g = config.graphics
    gl_ver = g.gl_version.replace(",", " ")
    loadPrcFileData("", f"load-display {g.load_display}")
    loadPrcFileData("", f"gl-version {gl_ver}")
    loadPrcFileData("", "framebuffer-multisample 1" if g.framebuffer_multisample else "framebuffer-multisample 0")
    loadPrcFileData("", f"multisamples {g.multisamples}")
    loadPrcFileData("", f"antialias-type {g.antialias_type}")

    if offscreen:
        loadPrcFileData("", "window-type none")
        loadPrcFileData("", "audio-library-name null")
    elif embedded:
        loadPrcFileData("", "window-type none")
        loadPrcFileData("", "undecorated true")
        loadPrcFileData("", "win-origin 0 0")
        loadPrcFileData("", "audio-library-name null")
