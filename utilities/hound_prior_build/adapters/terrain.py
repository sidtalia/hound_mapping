"""Gridded terrain sources in the alignment tools' local EN frame -> column tiles.

heightfield  one ground interval per cell from a GP grid (E, N, ground|z, std); label ground, no material.
             std_total = sqrt(std^2 + (sigma_h |slope|)^2), as in export_prior.py.
bag          heightfield of the bag-informed GP + the bag's structures and materials:
               struct class (structure_class.py) 1 building -> [ground, ground + building_h]
                                                 2 rigid, 3 vegetation -> [ground, top of the column's band voxels]
                                                   (footprint_h if none)
                                                 4 overhead -> the band voxels themselves (canopy, roofs), so the
                                                   slicer decides what is overhead
                                                 5 transient -> nothing (Sid: transients stay out of the prior)
               material (material_map.py) on the ground interval, conf by its source (lidar / OSM / nearest).
Cell centres of each UTM tile are taken to lat/lon, then to local EN, and the grids are sampled there.
"""
import json

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from hound_prior.columns import from_runs
from hound_prior.grid import LocalEN


def _tiles_over(grid, loc, E, N):
    ce, cn = np.meshgrid([E[0], E[-1]], [N[0], N[-1]])
    lat, lon = loc.to_ll(ce.ravel(), cn.ravel())
    ue, un = grid.to_utm(lat, lon)
    k0, k1 = grid.key(min(ue), min(un)), grid.key(max(ue), max(un))
    return [(i, j) for j in range(k0[1], k1[1] + 1) for i in range(k0[0], k1[0] + 1)]


def _local_centres(grid, loc, key):
    Ec, Nc = grid.centres(key)
    lat, lon = grid.to_ll(Ec.ravel(), Nc.ravel())
    return loc.from_ll(lat, lon)


def _nearest(EE, NN, v, e, n, fill=-1):
    i = np.round((n - NN[0]) / (NN[1] - NN[0])).astype(np.int64)
    j = np.round((e - EE[0]) / (EE[1] - EE[0])).astype(np.int64)
    ok = (i >= 0) & (i < len(NN)) & (j >= 0) & (j < len(EE))
    r = np.full(e.shape, fill, v.dtype)
    r[ok] = v[i[ok], j[ok]]
    return r


def _ground(GP, sigma_h):
    E, N = GP["E"], GP["N"]
    z = (GP["ground"] if "ground" in GP.files else GP["z"]).astype(np.float64)
    gy, gx = np.gradient(z, float(N[1] - N[0]), float(E[1] - E[0]))
    std = np.sqrt(GP["std"].astype(np.float64) ** 2 + (sigma_h * np.hypot(gx, gy)) ** 2)
    f = lambda v: RegularGridInterpolator((N, E), v, bounds_error=False, fill_value=np.nan)
    return f(z), f(std)


def heightfield_tiles(cfg, grid, classes, log=print):
    GP = np.load(cfg["gp"])
    A = json.load(open(cfg["align"]))
    loc = LocalEN(A["ref_lat"], A["ref_lon"])
    fz, fs = _ground(GP, cfg.get("sigma_h", 0.5))
    tiles, n = {}, grid.n
    gid = classes.id("ground")
    for key in _tiles_over(grid, loc, GP["E"], GP["N"]):
        e, nn = _local_centres(grid, loc, key)
        z, s = fz(np.column_stack([nn, e])), fs(np.column_stack([nn, e]))
        ok = np.isfinite(z)
        if ok.any():
            c = np.nonzero(ok)[0]
            tiles[key] = from_runs(key, n, cfg["name"], c, z[c] - cfg.get("thickness", 0.1), z[c], s[c], gid, 0.0, -1,
                                   classes.rank)
    log(f"  heightfield: {len(tiles)} tiles")
    return tiles, {"gp": cfg["gp"], "sigma_h": cfg.get("sigma_h", 0.5)}


def bag_tiles(cfg, grid, classes, log=print):
    GP, SC, MA, SF = np.load(cfg["gp"]), np.load(cfg["struct"]), np.load(cfg["material"]), np.load(cfg["struct_feat"])
    A = json.load(open(cfg["align"]))
    loc = LocalEN(A["ref_lat"], A["ref_lon"])
    fz, fs = _ground(GP, cfg.get("sigma_h", 0.5))
    lo_src = cfg.get("material_logodds", {"lidar": 2.3, "osm": 2.3, "nearest": 0.0})
    src_conf = np.array([lo_src["lidar"], lo_src["osm"], lo_src["nearest"]], np.float32)
    bh, fh = cfg.get("building_h", 10.0), cfg.get("footprint_h", 0.8)
    # band voxels -> struct class of their cell; column tops per class cell
    ve, vn = SF["en"][:, 0].astype(np.float64), SF["en"][:, 1].astype(np.float64)
    vz, vhag = SF["z"].astype(np.float64), SF["hag"].astype(np.float64)
    vcls = _nearest(SC["E"], SC["N"], SC["cls"], ve, vn)
    vlat, vlon = loc.to_ll(ve, vn)
    vE, vN = grid.to_utm(vlat, vlon)
    vE, vN = np.asarray(vE), np.asarray(vN)
    top_grid = np.full(SC["cls"].shape, np.nan)
    ii = np.round((vn - SC["N"][0]) / (SC["N"][1] - SC["N"][0])).astype(np.int64)
    jj = np.round((ve - SC["E"][0]) / (SC["E"][1] - SC["E"][0])).astype(np.int64)
    ok = (ii >= 0) & (ii < top_grid.shape[0]) & (jj >= 0) & (jj < top_grid.shape[1])
    np.fmax.at(top_grid, (ii[ok], jj[ok]), vhag[ok])
    ids = {k: classes.id(k) for k in ("ground", "building", "rigid", "vegetation", "overhead")}
    tiles, n, half = {}, grid.n, grid.res / 2
    for key in _tiles_over(grid, loc, GP["E"], GP["N"]):
        e, nn = _local_centres(grid, loc, key)
        q = np.column_stack([nn, e])
        z, s = fz(q), fs(q)
        inside = np.isfinite(z)
        if not inside.any():
            continue
        cls = _nearest(SC["E"], SC["N"], SC["cls"], e, nn)
        mat = _nearest(MA["E"], MA["N"], MA["label"], e, nn)
        msrc = _nearest(MA["E"], MA["N"], MA["source"], e, nn)
        conf = np.where(msrc >= 0, src_conf[np.clip(msrc, 0, 2)], 0.0)
        mat = np.where(mat == 2, -1, mat)                     # "structure" material belongs to the structure interval
        top = _nearest(SC["E"], SC["N"], top_grid, e, nn, np.nan)
        cells, zlo, zhi, zs, lab, cf, mt = [], [], [], [], [], [], []

        def add(c, a, b, sd, l, k, m):
            cells.append(c); zlo.append(a); zhi.append(b); zs.append(sd)
            lab.append(np.broadcast_to(l, c.shape)); cf.append(np.broadcast_to(k, c.shape)); mt.append(np.broadcast_to(m, c.shape))

        c = np.nonzero(inside)[0]
        add(c, z[c] - 0.1, z[c], s[c], ids["ground"], conf[c].astype(np.float32), mat[c].astype(np.int8))
        sconf = float(cfg.get("structure_conf", 2.3))
        for name, h_default, cap in (("building", bh, None), ("rigid", fh, 2.5), ("vegetation", fh, 2.5)):
            c = np.nonzero(inside & (cls == ids[name]))[0]
            if len(c):
                h = np.full(len(c), h_default) if name == "building" else np.where(np.isfinite(top[c]), np.minimum(top[c], cap), h_default)
                add(c, z[c], z[c] + np.maximum(h, 0.15), s[c], ids[name], sconf, classes.material(name))
        # overhead voxels in this tile
        E0, N0 = grid.origin(key)
        vm = (vcls == ids["overhead"]) & (vE >= E0) & (vE < E0 + grid.tile_m) & (vN >= N0) & (vN < N0 + grid.tile_m)
        if vm.any():
            vc = np.floor((vN[vm] - N0) / grid.res).astype(np.int64) * n + np.floor((vE[vm] - E0) / grid.res).astype(np.int64)
            add(vc, vz[vm] - half, vz[vm] + half, np.full(len(vc), 0.1), ids["overhead"], sconf, -1)
        cat = lambda L, dt: np.concatenate([np.asarray(v, dt) for v in L])
        tiles[key] = from_runs(key, n, cfg["name"], cat(cells, np.int64), cat(zlo, np.float32), cat(zhi, np.float32),
                               cat(zs, np.float32), cat(lab, np.uint8), cat(cf, np.float32), cat(mt, np.int8), classes.rank,
                               merge_eps=0.6 * grid.res)
    log(f"  bag: {len(tiles)} tiles")
    return tiles, {k: cfg[k] for k in ("gp", "struct", "material", "struct_feat", "align")}
