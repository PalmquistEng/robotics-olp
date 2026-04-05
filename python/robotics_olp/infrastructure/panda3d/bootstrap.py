"""Apply Panda3D/OpenGL PRC before ShowBase is imported."""

from __future__ import annotations

from panda3d.core import loadPrcFileData

from robotics_olp.config.models import ViewerConfig


def init_graphics(
    config: ViewerConfig,
    *,
    offscreen: bool = False,
) -> None:

    loadPrcFileData("", "notify-level warning")
    # Panda3D's linmath invert_from() fires "Tried to invert singular LMatrix4"
    # during internal shader-uniform computation (p3d_NormalMatrix, setShaderAuto,
    # CommonFilters/SSAO).  All our transforms are rigid, camera distance is
    # clamped, and no Python code does NodePath-relative matrix ops.  The warning
    # is non-fatal — Panda3D substitutes a zero matrix and rendering continues.
    loadPrcFileData("", "notify-level-linmath error")
    # Panda3D internally converts GeomTriangles to triangle strips for
    # rendering.  On macOS/Cocoa with our custom GLSL shaders this triggers
    # harmless GL_INVALID_OPERATION (0x502) in two GSG draw paths:
    #   - draw_tristrips_adj (line ~5855): glDrawArrays(GL_TRIANGLE_STRIP_ADJACENCY)
    #     requires a geometry shader we don't have.
    #   - draw_tristrips (line ~5682): glDrawArraysInstanced(GL_TRIANGLE_STRIP)
    #     with instanced count mismatch.
    # Both are Panda3D internals, not our code.  Rendering works because
    # Panda3D falls through to a working code path.  Keeping gl-check-errors
    # off to suppress the noise; set to #t for debugging new GL issues.
    loadPrcFileData("", "gl-check-errors #f")
    # Suppress the periodic GL error reports from the GSG (same harmless 0x502).
    loadPrcFileData("", "notify-level-glgsg warning")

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
