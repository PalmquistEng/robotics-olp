"""Panda3D infrastructure. Call init_graphics() before importing viewers."""

from robotics_olp.infrastructure.panda3d.bootstrap import init_graphics


def __getattr__(name: str) -> type:
    # Lazy import: standalone viewer used by `runner.py --standalone`
    if name == "PandaViewer":
        from robotics_olp.infrastructure.panda3d.viewer import PandaViewer
        return PandaViewer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["init_graphics", "PandaViewer"]
