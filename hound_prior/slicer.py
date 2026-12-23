"""Height slicer: column tile + reference height -> 2.5D layers, with the mapper's parameters.

Same window and parameters as hound_mapping's TSDF -> BEV (cuda/tsdf_color_to_bev.cu, finalize_from_bits_kernel):
window [z_ref + elev_z_min_rel, z_ref + elev_z_max_rel], robot_height_m, voxel_size. z_ref plays the role of the
mapper's clearing_z; where it comes from (odom, barometer, operator) is not this module's business.

Two floor rules:
  mapper     the kernel as written: scanning down, the first occupied bin has clearance = inf, so the top-most solid
             in the window is always the floor (robot_height_m never takes effect). Kept for parity with live maps.
  clearance  what the kernel's comments describe: a surface is the floor if the free gap above it, up to the solid
             above, is >= robot_height_m. A solid cut by the top of the window counts as a ceiling, not a floor.
             If no surface qualifies the column is blocked (floor = window top, like the mapper's walls).
Output per cell: found, blocked, elev, elev_std, label, conf, material.
"""
from dataclasses import dataclass

import numpy as np
import yaml

from .columns import NO_LABEL


@dataclass
class SliceParams:
    z_min_rel: float = -2.0
    z_max_rel: float = 2.0
    robot_height: float = 0.5
    step: float = 0.05
    rule: str = "mapper"

    @classmethod
    def from_mapper_yaml(cls, path, rule="mapper"):
        """Read elev_z_min_rel, elev_z_max_rel, robot_height_m, voxel_size from a mapper params file (any nesting)."""
        found = {}

        def walk(d):
            if isinstance(d, dict):
                for k, v in d.items():
                    if isinstance(v, (dict, list)):
                        walk(v)
                    elif k in ("elev_z_min_rel", "elev_z_max_rel", "robot_height_m", "voxel_size"):
                        found.setdefault(k, float(v))
            elif isinstance(d, list):
                for v in d:
                    walk(v)

        class Tolerant(yaml.SafeLoader):                    # mapper params carry python/tuple tags
            pass
        Tolerant.add_multi_constructor("", lambda loader, suffix, node: (
            loader.construct_sequence(node) if isinstance(node, yaml.SequenceNode) else
            loader.construct_mapping(node) if isinstance(node, yaml.MappingNode) else loader.construct_scalar(node)))
        walk(yaml.load(open(path), Loader=Tolerant))
        return cls(found.get("elev_z_min_rel", -1.0), found.get("elev_z_max_rel", 1.5), found.get("robot_height_m", 0.4),
                   found.get("voxel_size", 0.05), rule)


def slice_tile(tile, z_ref, P):
    """z_ref: scalar, or (n, n) per-cell reference heights (terrain-following window, loader.py)."""
    nn = tile.n * tile.n
    zr = np.broadcast_to(np.asarray(z_ref, np.float64), (tile.n, tile.n)).ravel()
    zmin, zmax = zr + P.z_min_rel, zr + P.z_max_rel
    cnt = tile.counts
    out = {
        "found": np.zeros(nn, bool), "blocked": np.zeros(nn, bool),
        "elev": np.full(nn, np.nan, np.float32), "elev_std": np.full(nn, np.nan, np.float32),
        "label": np.full(nn, NO_LABEL, np.uint8), "conf": np.zeros(nn, np.float32),
        "material": np.full(nn, -1, np.int8),
    }
    done = np.zeros(nn, bool)
    ceiling = np.full(nn, np.inf)
    first = np.full(nn, -1, np.int64)           # top-most in-window interval (for blocked columns)
    K = int(cnt.max()) if nn and len(tile.z_lo) else 0
    for k in range(K):
        cells = np.nonzero((cnt > k) & ~done)[0]
        if len(cells) == 0:
            break
        idx = tile.start[cells] + k
        lo, hi = tile.z_lo[idx], tile.z_hi[idx]
        inw = (hi >= zmin[cells]) & (lo <= zmax[cells])
        cells, idx, lo, hi = cells[inw], idx[inw], lo[inw], hi[inw]
        if len(cells) == 0:
            continue
        zt = zmax[cells]
        top = np.minimum(hi, zt)
        clipped = hi > zt
        f = first[cells] < 0
        first[cells[f]] = idx[f]
        if P.rule == "mapper":
            take = np.ones(len(cells), bool)
        else:
            take = ~clipped & ((ceiling[cells] - top) >= P.robot_height)
            ceiling[cells[~take]] = np.maximum(lo[~take], zmin[cells[~take]])
        c, i = cells[take], idx[take]
        out["found"][c] = True
        out["elev"][c] = top[take]
        out["blocked"][c] = clipped[take]
        for kk, src in (("elev_std", tile.z_std), ("label", tile.label), ("conf", tile.conf), ("material", tile.material)):
            out[kk][c] = src[i]
        done[c] = True
    # clearance rule: solid in the window but no surface with room above it -> blocked at the window top
    b = ~done & (first >= 0)
    if b.any():
        i = first[b]
        out["found"][b] = True
        out["blocked"][b] = True
        out["elev"][b] = zmax[b]
        for kk, src in (("elev_std", tile.z_std), ("label", tile.label), ("conf", tile.conf), ("material", tile.material)):
            out[kk][b] = src[i]
    return {k: v.reshape(tile.n, tile.n) for k, v in out.items()}
