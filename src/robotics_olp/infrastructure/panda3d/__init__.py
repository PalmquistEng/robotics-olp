"""Panda3D viewer. Call init_graphics(config.viewer) before importing PandaViewer."""

from robotics_olp.infrastructure.panda3d.bootstrap import init_graphics


def __getattr__(name: str):
    if name == "PandaViewer":
        from robotics_olp.infrastructure.panda3d.viewer import PandaViewer
        return PandaViewer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["PandaViewer", "init_graphics"]
