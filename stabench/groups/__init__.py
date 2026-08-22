"""Group implementations for the stability benchmark."""
from .base import Group
from .permutation import Permutation
from .rotation_groups import SO2, Cyclic, Yaw, YawCyclic
from .so3 import SO3
from . import rotations

__all__ = ["Group", "SO2", "Cyclic", "Yaw", "YawCyclic", "SO3", "Permutation",
           "rotations", "build_group"]


def build_group(name: str, **kwargs) -> Group:
    """Factory from a config string, e.g. ``"C3"``, ``"SO2"``, ``"SO3"``, ``"S5"``."""
    name = name.strip()
    if name.upper() == "SO2":
        return SO2()
    if name.upper() == "YAW":
        return Yaw()
    if name.upper().startswith("YAWC") and name[4:].isdigit():
        return YawCyclic(int(name[4:]))
    if name.upper() == "SO3":
        return SO3()
    if name.upper().startswith("C") and name[1:].isdigit():
        return Cyclic(int(name[1:]))
    if name.upper().startswith("S") and name[1:].isdigit():
        return Permutation(int(name[1:]), **kwargs)
    raise ValueError(f"Unknown group '{name}'")
