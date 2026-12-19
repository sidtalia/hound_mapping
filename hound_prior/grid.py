"""World tile grid: UTM metres, square tiles of TILE_M, cells of RES.

Tile key (i, j) covers E in [i T, (i + 1) T), N in [j T, (j + 1) T). Inside a tile, cell (row r, col c) covers
E in [E0 + c res, E0 + (c + 1) res), N in [N0 + r res, ...): rows go north, like the .f32 map grids.
Heights are absolute in the vertical datum named by the tile set (3DEP: NAVD88 metres).
"""
import math

import numpy as np


class TileGrid:
    def __init__(self, epsg=32610, tile_m=32.0, res=0.05):
        self.epsg, self.tile_m, self.res = int(epsg), float(tile_m), float(res)
        self.n = int(round(self.tile_m / self.res))
        assert abs(self.n * self.res - self.tile_m) < 1e-9, "tile_m must be a multiple of res"
        self._fwd = self._inv = None

    def _transformers(self):
        if self._fwd is None:                             # pyproj (extra "geo") only when lat/lon is converted
            try:
                from pyproj import Transformer
            except ImportError as e:
                raise ImportError("lat/lon <-> UTM needs pyproj: pip install -e 'hound_mapping[geo]'") from e
            self._fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{self.epsg}", always_xy=True)
            self._inv = Transformer.from_crs(f"EPSG:{self.epsg}", "EPSG:4326", always_xy=True)
        return self._fwd, self._inv

    def to_utm(self, lat, lon):
        return self._transformers()[0].transform(lon, lat)

    def to_ll(self, E, N):
        lon, lat = self._transformers()[1].transform(E, N)
        return lat, lon

    def key(self, E, N):
        return int(math.floor(E / self.tile_m)), int(math.floor(N / self.tile_m))

    def origin(self, key):
        return key[0] * self.tile_m, key[1] * self.tile_m

    def neighbours(self, key, r=1):
        return [(key[0] + di, key[1] + dj) for dj in range(-r, r + 1) for di in range(-r, r + 1)]

    def centres(self, key):
        """Cell-centre E, N arrays (n x n), row = north index."""
        E0, N0 = self.origin(key)
        c = (np.arange(self.n) + 0.5) * self.res
        return np.meshgrid(E0 + c, N0 + c)

    def chebyshev_to_tile(self, E, N, key):
        """Distance (m, max-norm) from a point to a tile's rectangle; 0 inside."""
        E0, N0 = self.origin(key)
        dx = max(E0 - E, 0.0, E - (E0 + self.tile_m))
        dy = max(N0 - N, 0.0, N - (N0 + self.tile_m))
        return max(dx, dy)

    def meta(self):
        return {"epsg": self.epsg, "tile_m": self.tile_m, "res": self.res}

    @classmethod
    def from_meta(cls, m):
        return cls(m["epsg"], m["tile_m"], m["res"])


class LocalEN:
    """The equirectangular local EN frame of the alignment tools (make_align_ui.py): metres around ref lat/lon."""
    R = 6378137.0

    def __init__(self, ref_lat, ref_lon):
        self.lat0, self.lon0 = float(ref_lat), float(ref_lon)
        self.cl = math.cos(math.radians(self.lat0))

    def to_ll(self, e, n):
        return (self.lat0 + np.degrees(np.asarray(n) / self.R), self.lon0 + np.degrees(np.asarray(e) / (self.R * self.cl)))

    def from_ll(self, lat, lon):
        return (np.radians(np.asarray(lon) - self.lon0) * self.R * self.cl, np.radians(np.asarray(lat) - self.lat0) * self.R)
