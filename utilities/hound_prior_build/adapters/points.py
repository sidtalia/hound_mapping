"""Airborne lidar points (utilities/tools/fetch_3dep.py output: USGS 3DEP EPT, local metres around lat0/lon0) -> column tiles.

Ground: class 2 points, mean per `ground_res` cell (0.5 m), gaps filled by linear interpolation (nearest outside the
hull), Gaussian-smoothed (`ground_sigma` cells); fine cells take it bilinearly: interval [g - 0.1, g], label ground.
Above-ground points (not classes 2, 7, 18; height above ground hag > `min_hag`) are binned into `col_res` columns
(0.5 m; ~4 points per column at 15 pts/m2). Per column: multi-return share mr (pulses with > 1 return: foliage), top.
  low         hag <= `low_max` (2.5 m): vegetation if mr >= `veg_mr` else rigid; solid from the ground up to the top
              (shrubs, walls, posts, trunks where the scan hit them)
  roof        top above low_max, mr < `roof_mr`, in a connected patch of such columns >= `roof_min_m2`, plus holes
              in a patch < `roof_hole_m2` (25 m2: skylights, HVAC, speckle): building, solid from the ground (airborne
              lidar sees roofs, not walls); larger holes (courtyards) stay open
  canopy      the other high columns: overhead, an interval per occupied `z_bin` run (the ground continues below);
              the column's low points still give a low solid (vegetation)
Conf / z_std per label from the source config (builder's conf / z_std); ground conf 0 (geometry only).
The scan date (2021) predates the robot data: newer structures are missing, demolished ones remain.
"""
import numpy as np
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator, griddata

from hound_prior.columns import from_runs
from .. import require


def _utm(D, grid):
    require("pyproj", "geo")
    from pyproj import Transformer
    lat0, lon0 = float(D["lat0"]), float(D["lon0"])
    t = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    cx, cy = t.transform(lon0, lat0)
    k = 1.0 / np.cos(np.radians(lat0))
    to = Transformer.from_crs("EPSG:3857", f"EPSG:{grid.epsg}", always_xy=True)
    return to.transform(cx + D["x_e"] * k, cy + D["y_e"] * k)


def als_tiles(cfg, grid, classes, log=print):
    D = np.load(cfg["path"], allow_pickle=True)
    E, N = (np.asarray(v) for v in _utm(D, grid))
    z = D["z"].astype(np.float64)
    cl = D["classification"]
    nret = D["number_of_returns"]
    reg = cfg.get("_region")
    if reg:
        k = (E >= reg[0]) & (E < reg[2]) & (N >= reg[1]) & (N < reg[3])
        E, N, z, cl, nret = E[k], N[k], z[k], cl[k], nret[k]
    gres, cres, zb = cfg.get("ground_res", 0.5), cfg.get("col_res", 0.5), cfg.get("z_bin", 0.25)
    min_hag, low_max = cfg.get("min_hag", 0.3), cfg.get("low_max", 2.5)
    veg_mr, roof_mr, roof_m2 = cfg.get("veg_mr", 0.3), cfg.get("roof_mr", 0.25), cfg.get("roof_min_m2", 16.0)
    conf = cfg["_conf"]
    zstd = cfg["_z_std"]
    lab = {k: classes.id(k) for k in ("ground", "building", "rigid", "vegetation", "overhead")}
    cf = lambda name: float(conf[lab[name]]) if np.ndim(conf) else float(conf)
    zs = lambda name: float(zstd[lab[name]]) if np.ndim(zstd) else float(zstd)

    # ---- ground grid
    x0 = np.floor(E.min() / gres) * gres
    y0 = np.floor(N.min() / gres) * gres
    W = int(np.ceil((E.max() - x0) / gres)) + 1
    H = int(np.ceil((N.max() - y0) / gres)) + 1
    g = cl == 2
    gi = np.clip(((N[g] - y0) / gres).astype(int), 0, H - 1)
    gj = np.clip(((E[g] - x0) / gres).astype(int), 0, W - 1)
    s = np.zeros((H, W))
    c = np.zeros((H, W))
    np.add.at(s, (gi, gj), z[g])
    np.add.at(c, (gi, gj), 1)
    known = c > 0
    G = np.where(known, s / np.maximum(c, 1), np.nan)
    yy, xx = np.nonzero(known)
    qy, qx = np.nonzero(~known)
    if len(qy):
        fill = griddata((yy, xx), G[known], (qy, qx), method="linear")
        bad = ~np.isfinite(fill)
        if bad.any():
            fill[bad] = griddata((yy, xx), G[known], (qy[bad], qx[bad]), method="nearest")
        G[qy, qx] = fill
    G = ndimage.gaussian_filter(G, cfg.get("ground_sigma", 1.0))
    gy_c, gx_c = y0 + (np.arange(H) + 0.5) * gres, x0 + (np.arange(W) + 0.5) * gres
    Gf = RegularGridInterpolator((gy_c, gx_c), G, bounds_error=False, fill_value=None)
    gdist = ndimage.distance_transform_edt(~known) * gres           # metres to the nearest ground return

    # ---- above-ground columns
    a = ~np.isin(cl, [2, 7, 18])
    hag = z - Gf(np.column_stack([N, E]))
    a &= hag > min_hag
    pe, pn, pz, ph, pm = E[a], N[a], z[a], hag[a], nret[a] > 1
    ci = np.floor(pn / cres).astype(np.int64)
    cj = np.floor(pe / cres).astype(np.int64)
    ci0, cj0 = ci.min(), cj.min()
    Hc, Wc = int(ci.max() - ci0 + 1), int(cj.max() - cj0 + 1)
    flat = (ci - ci0) * Wc + (cj - cj0)
    cnt = np.bincount(flat, minlength=Hc * Wc)
    mr = np.bincount(flat, pm, minlength=Hc * Wc) / np.maximum(cnt, 1)
    top = np.full(Hc * Wc, -np.inf)
    np.maximum.at(top, flat, ph)
    topz = np.full(Hc * Wc, -np.inf)
    np.maximum.at(topz, flat, pz)
    low_pts = ph <= low_max
    lowtop = np.full(Hc * Wc, -np.inf)
    np.maximum.at(lowtop, flat[low_pts], pz[low_pts])
    occ = cnt > 0
    high = occ & (top > low_max)
    roofish = (high & (mr < roof_mr)).reshape(Hc, Wc)
    lbl, nl = ndimage.label(roofish, np.ones((3, 3)))
    area = np.bincount(lbl.ravel(), minlength=nl + 1) * cres * cres
    roof2 = roofish & (area[lbl] >= roof_m2)
    holes = ndimage.binary_fill_holes(roof2) & ~roof2                # skylights, HVAC, speckle inside a roof
    hl, nh = ndimage.label(holes)
    harea = np.bincount(hl.ravel(), minlength=nh + 1) * cres * cres
    roof = (roof2 | (holes & (harea[hl] < cfg.get("roof_hole_m2", 25.0)))).ravel()
    canopy = high & ~roof
    low = occ & ~high & ~roof
    # filled holes take the roof height from the roof around them (spread inwards, at most 25 steps)
    T = np.where(roof2, topz.reshape(Hc, Wc), -np.inf)
    need = (roof.reshape(Hc, Wc) & ~roof2)
    for _ in range(25):
        if not np.isinf(T[need]).any():
            break
        T = np.where(need & np.isinf(T), ndimage.maximum_filter(T, 3), T)
    topz = np.where(need.ravel(), T.ravel(), topz)
    # canopy runs: occupied z bins per canopy column, joined across gaps of one bin
    cp = canopy[flat] & ~low_pts
    rows = []                                                       # (col, z_lo, z_hi)
    if cp.any():
        key = np.stack([flat[cp], np.floor(pz[cp] / zb).astype(np.int64)], 1)
        u = np.unique(key, axis=0)
        new = np.ones(len(u), bool)
        new[1:] = (u[1:, 0] != u[:-1, 0]) | (u[1:, 1] > u[:-1, 1] + 2)
        gid = np.cumsum(new) - 1
        blo = np.full(gid[-1] + 1, np.iinfo(np.int64).max)
        np.minimum.at(blo, gid, u[:, 1])
        bhi = np.full(gid[-1] + 1, np.iinfo(np.int64).min)
        np.maximum.at(bhi, gid, u[:, 1])
        rows = (u[new, 0], blo * zb, (bhi + 1) * zb)
    log(f"  als: {len(z)} points in region, ground cells known {known.mean():.0%}; columns: roof {roof.sum() * cres**2:.0f} m2, "
        f"canopy {canopy.sum() * cres**2:.0f} m2, low {low.sum() * cres**2:.0f} m2")

    # ---- tiles
    n, res = grid.n, grid.res
    f = int(round(cres / res))                                      # fine cells per column side
    tiles = {}
    bb = [E.min(), N.min(), E.max(), N.max()]                       # tiles over the points (already region-clipped)
    keys = {(i, j) for i in range(int(np.floor(bb[0] / grid.tile_m)), int(np.floor(bb[2] / grid.tile_m)) + 1)
            for j in range(int(np.floor(bb[1] / grid.tile_m)), int(np.floor(bb[3] / grid.tile_m)) + 1)}
    colE = (np.arange(Hc * Wc) % Wc + cj0) * cres                    # column south-west corners
    colN = (np.arange(Hc * Wc) // Wc + ci0) * cres
    for key in sorted(keys):
        E0, N0 = grid.origin(key)
        e = E0 + (np.arange(n) + 0.5) * res
        nn = N0 + (np.arange(n) + 0.5) * res
        EE, NN = np.meshgrid(e, nn)
        gz = Gf(np.column_stack([NN.ravel(), EE.ravel()]))
        gd = ndimage.map_coordinates(gdist, [((NN.ravel() - y0) / gres - 0.5), ((EE.ravel() - x0) / gres - 0.5)],
                                     order=0, mode="nearest")
        inside = gd < cfg.get("max_gap_m", 25.0)                     # no ground guess far from any ground return
        cells, zlo, zhi, zstd_, labs, confs = [], [], [], [], [], []
        ci_ = np.nonzero(inside)[0]
        cells.append(ci_)
        zlo.append(gz[ci_] - 0.1)
        zhi.append(gz[ci_])
        zstd_.append(np.full(len(ci_), zs("ground")) + 0.05 * gd[ci_])
        labs.append(np.full(len(ci_), lab["ground"]))
        confs.append(np.zeros(len(ci_)))
        tc = (colE >= E0 - 1e-6) & (colE < E0 + grid.tile_m - 1e-6) & (colN >= N0 - 1e-6) & (colN < N0 + grid.tile_m - 1e-6)

        def expand(cols, lo, hi, name):
            if len(cols) == 0:
                return
            r0 = np.round((colN[cols] - N0) / res).astype(np.int64)
            c0 = np.round((colE[cols] - E0) / res).astype(np.int64)
            dr, dc = np.meshgrid(np.arange(f), np.arange(f), indexing="ij")
            cc = ((r0[:, None] + dr.ravel()) * n + (c0[:, None] + dc.ravel())).ravel()
            g_ = gz[cc]
            lo_ = np.repeat(lo, f * f) if lo is not None else g_ - 0.1
            hi_ = np.repeat(hi, f * f)
            ok = hi_ > lo_
            cells.append(cc[ok])
            zlo.append(lo_[ok])
            zhi.append(hi_[ok])
            zstd_.append(np.full(ok.sum(), zs(name)))
            labs.append(np.full(ok.sum(), lab[name]))
            confs.append(np.full(ok.sum(), cf(name)))

        rc = np.nonzero(tc & roof)[0]
        expand(rc, None, topz[rc], "building")
        for kind, sel in (("vegetation", mr >= veg_mr), ("rigid", mr < veg_mr)):
            lc = np.nonzero(tc & low & sel)[0]
            expand(lc, None, topz[lc], kind)
        cc_ = np.nonzero(tc & canopy & np.isfinite(lowtop))[0]          # what the scan saw under the canopy
        expand(cc_, None, lowtop[cc_], "vegetation")
        if len(rows):
            m = tc[rows[0]]
            expand(rows[0][m], rows[1][m], rows[2][m], "overhead")
        cat = lambda L, dt: np.concatenate(L).astype(dt)
        if sum(len(x) for x in cells):
            tiles[key] = from_runs(key, n, cfg["name"], cat(cells, np.int64), cat(zlo, np.float32), cat(zhi, np.float32),
                                   cat(zstd_, np.float32), cat(labs, np.uint8), cat(confs, np.float32),
                                   np.full(sum(len(x) for x in cells), -1, np.int8), classes.rank,
                                   merge_eps=0.6 * res)
    log(f"  als: {len(tiles)} tiles")
    return tiles, {"path": cfg["path"], "dataset": str(D["dataset"]), "roof_m2": float(roof.sum() * cres ** 2),
                   "canopy_m2": float(canopy.sum() * cres ** 2), "low_m2": float(low.sum() * cres ** 2)}
