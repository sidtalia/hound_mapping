"""Offline prior map building (tile sets from CAD, meshes, airborne lidar, terrain, the robot's own bags).

Not needed on the robot: the runtime side is hound_prior. Install the readers you need as extras, e.g.
pip install -e "hound_mapping[ifc,dxf]" or "hound_mapping[all]".
"""
import importlib


def require(module, extra):
    """Import an optional dependency, or fail with the extra that provides it."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(f"{module} is not installed: pip install -e 'hound_mapping[{extra}]'") from e
