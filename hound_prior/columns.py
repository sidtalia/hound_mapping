"""Column tiles: the 3D prior of one source in one tile, stored as solid z-intervals per cell.

Per cell, a list of disjoint solid intervals [z_lo, z_hi] (absolute metres), sorted top first. Each interval carries
the class of its top surface (label), the log-odds strength of that label (conf), a material id and a height std.
This is the height-sliceable form of every source (CAD, mesh, DEM, bag lidar): the slicer (slicer.py) reads it the
way the mapper reads TSDF columns. Storage is CSR: start[k]..start[k+1] are cell k's intervals, k = row * n + col.
"""
import json
from dataclasses import dataclass, field

import numpy as np

NO_LABEL = 255


@dataclass
class ColumnTile:
    key: tuple
    n: int
    source: str
    start: np.ndarray            # (n*n + 1,) int64
    z_lo: np.ndarray             # (m,) float32
    z_hi: np.ndarray
    z_std: np.ndarray
    label: np.ndarray            # (m,) uint8
    conf: np.ndarray             # (m,) float32
    material: np.ndarray         # (m,) int8, -1 none
    meta: dict = field(default_factory=dict)

    @property
    def counts(self):
        return np.diff(self.start)

    def save(self, path):
        np.savez_compressed(path, key=np.array(self.key), n=self.n, source=self.source, start=self.start,
                            z_lo=self.z_lo, z_hi=self.z_hi, z_std=self.z_std.astype(np.float16), label=self.label,
                            conf=self.conf.astype(np.float16), material=self.material, meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(tuple(int(v) for v in d["key"]), int(d["n"]), str(d["source"]), d["start"].astype(np.int64),
                   d["z_lo"], d["z_hi"], d["z_std"].astype(np.float32), d["label"], d["conf"].astype(np.float32),
                   d["material"], json.loads(str(d["meta"])))


def from_runs(key, n, source, cell, z_lo, z_hi, z_std, label, conf, material, label_rank=None, meta=None, merge_eps=1e-3):
    """Build a tile from loose intervals (any order, may overlap). Overlapping or touching intervals of a cell are
    merged; the merged interval keeps the attributes of its highest top (ties: higher label_rank[label] wins)."""
    cell = np.asarray(cell, np.int64)
    m = len(cell)
    a = lambda v, dt: np.broadcast_to(np.asarray(v, dt), (m,)).copy()
    z_lo, z_hi, z_std = a(z_lo, np.float32), a(z_hi, np.float32), a(z_std, np.float32)
    label, conf, material = a(label, np.uint8), a(conf, np.float32), a(material, np.int8)
    if m == 0:
        e = np.zeros(0)
        return ColumnTile(key, n, source, np.zeros(n * n + 1, np.int64), e.astype(np.float32), e.astype(np.float32),
                          e.astype(np.float32), e.astype(np.uint8), e.astype(np.float32), e.astype(np.int8), meta or {})
    rank = np.zeros(256, np.int32) if label_rank is None else np.asarray(label_rank, np.int32)
    o = np.lexsort((z_lo, cell))
    cell, z_lo, z_hi, z_std, label, conf, material = (v[o] for v in (cell, z_lo, z_hi, z_std, label, conf, material))
    # running max of z_hi within each cell (shift cells apart so one accumulate works)
    span = float(max(np.abs(z_lo).max(), np.abs(z_hi).max())) * 4 + 10.0
    run_hi = np.maximum.accumulate(z_hi.astype(np.float64) + cell * span) - cell * span
    new = np.ones(m, bool)
    new[1:] = (cell[1:] != cell[:-1]) | (z_lo[1:] > run_hi[:-1] + merge_eps)
    g = np.cumsum(new) - 1
    G = g[-1] + 1
    g_lo = np.full(G, np.inf, np.float32)
    np.minimum.at(g_lo, g, z_lo)
    g_hi = np.full(G, -np.inf, np.float32)
    np.maximum.at(g_hi, g, z_hi)
    # representative = top-most member (tie -> label rank)
    rep_order = np.lexsort((rank[label], z_hi, g))
    last = np.ones(m, bool)
    last[:-1] = g[rep_order][1:] != g[rep_order][:-1]
    rep = rep_order[last]
    g_cell = cell[rep]
    # store top first within each cell
    o2 = np.lexsort((-g_hi, g_cell))
    rep, g_cell, g_lo, g_hi = rep[o2], g_cell[o2], g_lo[o2], g_hi[o2]
    start = np.zeros(n * n + 1, np.int64)
    np.add.at(start, g_cell + 1, 1)
    start = np.cumsum(start)
    return ColumnTile(key, n, source, start, g_lo, g_hi, z_std[rep], label[rep], conf[rep], material[rep], meta or {})


def from_voxels(key, n, source, ix, iy, iz, z_base, step, label, conf, material, z_std, label_rank=None, meta=None):
    """Tile-local voxel indices (ix col, iy row, iz up from z_base) -> runs of consecutive voxels per cell."""
    cell = np.asarray(iy, np.int64) * n + np.asarray(ix, np.int64)
    iz = np.asarray(iz, np.int64)
    z_lo = z_base + iz * step
    return from_runs(key, n, source, cell, z_lo, z_lo + step, z_std, label, conf, material, label_rank, meta,
                     merge_eps=step * 0.01)


def concat(tiles, label_rank=None):
    """Union of several tiles of the same key (e.g. ground + structures of one source)."""
    t0 = tiles[0]
    cells, parts = [], {k: [] for k in ("z_lo", "z_hi", "z_std", "label", "conf", "material")}
    for t in tiles:
        cells.append(np.repeat(np.arange(t.n * t.n), t.counts))
        for k in parts:
            parts[k].append(getattr(t, k))
    c = lambda k: np.concatenate(parts[k])
    return from_runs(t0.key, t0.n, t0.source, np.concatenate(cells), c("z_lo"), c("z_hi"), c("z_std"), c("label"),
                     c("conf"), c("material"), label_rank, t0.meta)
