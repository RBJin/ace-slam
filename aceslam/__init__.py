"""Paper-aligned ACE-SLAM implementation."""

__all__ = ["ACESLAMSystem"]


def __getattr__(name):
    if name == "ACESLAMSystem":
        from .system import ACESLAMSystem

        return ACESLAMSystem
    raise AttributeError(name)
