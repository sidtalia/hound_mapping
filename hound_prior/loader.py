"""Tile streaming around the robot (reference implementation for the robot-side loader).

update(E, N): makes sure every source's tiles in the 3 x 3 block around the robot's tile are loaded or loading
(background threads), and drops tiles whose max-norm distance from the robot is > tile_m (1 + hysteresis): Sid's
"more than 1 tile away", with a margin so driving along a tile edge does not load and drop the same tiles.
window(z_ref): every loaded tile of the 3 x 3 block sliced at z_ref (slicer.py, mapper parameters) and composed per
pixel (compose.py) into one (3n x 3n) window; tiles still loading or absent give no prior there. Slices are cached
per tile and only recomputed when z_ref moves by more than `requant` (default: the voxel size).
follow (tileset loader.follow: {source, sigma_m}, off by default): one z_ref for a 96 m window cuts hills out of the
+-2 m slice, so the reference can follow the terrain: z_ref(cell) = z_ref + G(cell) - G(robot), with G the top surface
of `source` (a bare-earth DEM) smoothed by sigma_m. Near the robot G(cell) - G(robot) ~ 0, so the mapper's own window
is unchanged there. Inside buildings a bare-earth DEM is smooth, so floors keep their storey.
"""
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .classes import Classes
from .columns import NO_LABEL, ColumnTile
from .compose import compose
from .grid import TileGrid
from .slicer import SliceParams, slice_tile


class TileLoader:
    def __init__(self, root, workers=2, rule=None, slice_params=None):
        self.root = Path(root)
        ts = yaml.safe_load(open(self.root / "tileset.yaml"))
        self.ts = ts
        self.grid = TileGrid(**ts["grid"])
        self.classes = Classes(self.root / ts.get("classes_copy", "prior_classes.yaml"))
        sp = ts.get("slice", {})
        if slice_params is not None:
            self.P = slice_params
        elif sp.get("mapper_params") and "z_min_rel" not in sp:
            self.P = SliceParams.from_mapper_yaml(sp["mapper_params"], rule or sp.get("rule", "mapper"))
        else:
            self.P = SliceParams(**{k: v for k, v in sp.items() if k in SliceParams.__dataclass_fields__})
        if rule:
            self.P.rule = rule
        self.sources = [s for s in ts["sources"] if (self.root / s).is_dir()]
        self.priority = ts["priority"]
        self.hyst = float(ts.get("loader", {}).get("hysteresis", 0.25))
        self.requant = float(ts.get("loader", {}).get("requant", self.P.step))
        self.tiles, self.futures, self.slices = {}, {}, {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(workers)
        self.centre = None
        self.robot = None
        self.follow = ts.get("loader", {}).get("follow")
        self.log = []                                       # (event, source, key) for tests

    def _load(self, src, key):
        p = self.root / src / f"{key[0]}_{key[1]}.npz"
        t = ColumnTile.load(p) if p.exists() else None
        with self.lock:
            self.tiles[(src, key)] = t
            self.futures.pop((src, key), None)
            self.log.append(("loaded", src, key))

    def update(self, E, N, wait=False):
        self.centre = self.grid.key(E, N)
        self.robot = (E, N)
        want = self.grid.neighbours(self.centre, 1)
        lim = self.grid.tile_m * (1 + self.hyst)
        with self.lock:
            for (src, key) in list(self.tiles):
                if self.grid.chebyshev_to_tile(E, N, key) > lim:
                    del self.tiles[(src, key)]
                    for k in [k for k in self.slices if k[:2] == (src, key)]:
                        del self.slices[k]
                    self.log.append(("dropped", src, key))
            for src in self.sources:
                for key in want:
                    if (src, key) not in self.tiles and (src, key) not in self.futures:
                        self.futures[(src, key)] = self.pool.submit(self._load, src, key)
            fut = list(self.futures.values())
        if wait:
            for f in fut:
                f.result()
        return self.loaded_keys()

    def loaded_keys(self):
        with self.lock:
            return {k for k, t in self.tiles.items()}

    def _slice(self, src, key, z_ref, zkey=None):
        t = self.tiles.get((src, key))
        if t is None:
            return None
        zq = zkey if zkey is not None else (round(z_ref / self.requant) if self.requant > 0 else z_ref)
        ck = (src, key, zq)
        if ck not in self.slices:
            for k in [k for k in self.slices if k[:2] == (src, key)]:
                del self.slices[k]
            self.slices[ck] = slice_tile(t, z_ref, self.P)
        return self.slices[ck]

    def _reference(self, z_ref):
        """Per-cell reference heights over the 3x3 window (follow mode), and the robot's G."""
        from scipy import ndimage
        n, (ci, cj) = self.grid.n, self.centre
        src, sig = self.follow["source"], float(self.follow.get("sigma_m", 5.0))
        G = np.full((3 * n, 3 * n), np.nan)
        for dj in range(3):
            for di in range(3):
                t = self.tiles.get((src, (ci - 1 + di, cj - 1 + dj)))
                if t is not None:
                    top = np.full(n * n, np.nan)
                    c = t.counts > 0
                    top[c] = t.z_hi[t.start[:-1][c]]          # top-most interval of each cell
                    G[dj * n:(dj + 1) * n, di * n:(di + 1) * n] = top.reshape(n, n)
        ok = np.isfinite(G)
        if not ok.any():
            return None, None
        b = max(1, int(round(0.5 / self.grid.res)))        # smooth on a 0.5 m grid, then upsample
        S = G.shape[0] // b
        Gb = np.where(ok, G, 0.0)[:S * b, :S * b].reshape(S, b, S, b).sum((1, 3))
        Wb = ok[:S * b, :S * b].reshape(S, b, S, b).sum((1, 3)).astype(float)
        s = sig / (self.grid.res * b)
        num = ndimage.gaussian_filter(Gb, s, mode="nearest")
        den = ndimage.gaussian_filter(Wb, s, mode="nearest")
        Gs = np.where(den > 1e-3 * b * b, num / np.maximum(den, 1e-9), np.nan)
        Gs = np.repeat(np.repeat(Gs, b, 0), b, 1)
        E0, N0 = self.grid.origin((ci - 1, cj - 1))
        r = int((self.robot[1] - N0) / self.grid.res)
        c = int((self.robot[0] - E0) / self.grid.res)
        g0 = Gs[r, c]
        if not np.isfinite(g0):
            return None, None
        return np.where(np.isfinite(Gs), z_ref + Gs - g0, z_ref), g0

    def window(self, z_ref):
        n, ci, cj = self.grid.n, *self.centre
        zr_win = None
        if self.follow:
            with self.lock:
                zr_win, g0 = self._reference(z_ref)
        W = 3 * n
        names = list(self.sources)
        out = None
        empty = {"found": np.zeros((n, n), bool), "blocked": np.zeros((n, n), bool),
                 "elev": np.full((n, n), np.nan, np.float32), "elev_std": np.full((n, n), np.nan, np.float32),
                 "label": np.full((n, n), NO_LABEL, np.uint8), "conf": np.zeros((n, n), np.float32),
                 "material": np.full((n, n), -1, np.int8)}
        for dj in range(3):
            for di in range(3):
                key = (ci - 1 + di, cj - 1 + dj)
                with self.lock:
                    if zr_win is None:
                        sl = {s: (self._slice(s, key, z_ref) or empty) for s in names}
                    else:
                        zr_t = zr_win[dj * n:(dj + 1) * n, di * n:(di + 1) * n]
                        zk = ("follow", self.centre, round(z_ref / self.requant), round(float(g0) / self.requant))
                        sl = {s: (self._slice(s, key, zr_t, zk) or empty) for s in names}
                comp = compose(sl, self.priority, self.classes, self.ts.get("semantic_z_tol", 0.3))
                if out is None:
                    out = {k: (np.zeros(v.shape[:-2] + (W, W), v.dtype) if isinstance(v, np.ndarray) else v)
                           for k, v in comp.items()}
                    for k, v in out.items():
                        if isinstance(v, np.ndarray) and v.dtype.kind == "f":
                            v[:] = np.nan if k in ("elev", "elev_std") else 0
                r0, c0 = dj * n, di * n
                for k, v in comp.items():
                    if isinstance(v, np.ndarray):
                        out[k][..., r0:r0 + n, c0:c0 + n] = v
        E0, N0 = self.grid.origin((ci - 1, cj - 1))
        out.update({"E0": E0, "N0": N0, "res": self.grid.res, "z_ref": z_ref, "rule": self.P.rule,
                    "follow": bool(zr_win is not None)})
        return out

    def close(self):
        self.pool.shutdown(wait=True)
