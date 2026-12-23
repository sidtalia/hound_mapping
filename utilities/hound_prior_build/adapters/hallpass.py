"""HallPass building data (hallpass-buildings-v1: floors/<level>.geojson per building + frames.json) -> column runs.

Frames (README / frames.json): building frame -> site = R(yaw) * p + (x, y); site = UTM 10N - origin_utm. Heights:
frames.json level elevations (NAVD88), overridable per level with `elevations: {"allen/02": 41.5}`. Each building's
elevation_status sets the floor z_std (`z_std_by_status`).

Per level, with fz its elevation and fz_next the next level's:
  slab       floor_outline minus voids, stair rooms, the stair-line region and lift shafts: [fz - slab, fz], floor
  roof       where the level above does not cover this level's outline (a basement under a plaza, a terrace):
             [fz_next - slab, fz_next], geometry only (no label, so outdoor semantics come from other sources)
  full walls WALL-FULL, GLAZING, WALL-CAVITY, WALL-MOVE (wall) and COLUMNS (rigid): [fz - slab, fz_next - slab - gap]
             (the gap keeps a wall from merging into the slab above and taking its label); top level: fz + top_wall_h
             Walls more than 0.5 m outside the floor outline are site walls: [fz - slab, fz + site_wall_h]. Linework
             inside a void (eroded 0.3 m; plans cross open-to-below areas with an X) is dropped.
  low items  ROOF-PARAPET, WALL-PART-HEIGHT, HANDRAIL, FENCE, toilet partitions, CASEWORK, ROOF-GLAZING: [fz - slab,
             fz + heights[item]]
  furniture  polygons with their height_m (placeholders in v1: `furniture_conf`)
  doors      door_opening lines: a door mark (thin interval at fz) across the opening, and walls cleared there; the
             DOOR layer (leaf and swing) is ignored, so a door drawn closed never blocks
  stairs     stairs3d records (campus/site_data.js: cores, switchbacks, feature flights) -> treads and landings as thin
             slabs at their heights, label stairs, z_std `stairs_z_std`; the rest of the stair region (stair rooms,
             STAIRS lines) -> a stairs mark at fz; a stair region with no stairs3d record -> mark with z_std
             `stairs_plan_z_std` (a plan has no tread heights)
  lifts      shafts (elevator rooms, elevator_car) are open; a lift mark at fz on the cabin at every level the lift
             serves (site_data.js lifts, from the RMF map) and on elevator_car polygons
Classes not listed (door, door_glazing, elevator linework, rooms' access class, zones, nets) are not geometry and are
skipped; counts go to the log.
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from hound_prior.columns import NO_LABEL
from ..geometry import cat_runs, disk, poly_mask, raster_paths

FULL = {("wall", "WALL-FULL"): "wall", ("glazing", "GLAZING"): "wall", ("wall_cavity", None): "wall",
        ("wall_movable", None): "wall", ("column", None): "rigid"}
LOW = {("wall", "ROOF-PARAPET"): ("parapet", "wall"), ("wall_partial", None): ("wall_partial", "wall"),
       ("handrail", None): ("handrail", "rigid"), ("fence", None): ("fence", "rigid"),
       ("partition", None): ("partition", "rigid"), ("casework", None): ("casework", "rigid"),
       ("glazing", "ROOF-GLAZING"): ("roof_glazing", "rigid")}
HEIGHTS = {"parapet": 1.1, "wall_partial": 1.2, "handrail": 1.0, "fence": 1.2, "partition": 2.0, "casework": 0.9,
           "roof_glazing": 1.0}


def _site_data(path):
    if not path or not Path(path).exists():
        return {}
    t = Path(path).read_text()
    return json.loads(t[t.index("{"):t.rindex("}") + 1])


def _rect(c, yaw, u0, u1, v0, v1):
    """Rectangle [u0,u1] x [v0,v1] in a frame at c rotated by yaw (u along yaw, v to its left) -> (4, 2) corners."""
    cu, su = np.cos(yaw), np.sin(yaw)
    uv = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], float)
    return np.asarray(c, float) + uv[:, :1] * [cu, su] + uv[:, 1:] * [-su, cu]


def stair_pieces(s, thick=0.2):
    """A stairs3d record -> [(polygon (k,2) site frame, z_top)], the same geometry the HallPass viewer draws."""
    out = []
    if s["kind"] == "feature":
        for f in s["flights"]:
            a, b = np.array(f["a"], float), np.array(f["b"], float)
            yaw = np.arctan2(*(b - a)[::-1])
            r = (f["z1"] - f["z0"]) / f["n"]
            for k in range(f["n"]):
                out.append((_rect(a, yaw, -f["going"] + k * f["going"], k * f["going"], -f["w"] / 2, f["w"] / 2),
                            f["z0"] + (k + 1) * r))
        for la in s.get("landings", []):
            out.append((np.array(la["r"], float).reshape(-1, 2), la["z"]))
        return out
    c, yaw, L, W, r, R, z0 = (s["cx"], s["cy"]), s["yaw"], s["L"], s["W"], s["riser_m"], s["risers"], s["z0"]

    def flight(u0, d, v0, v1, zs, n, gd):
        for k in range(n):
            ua, ub = u0 + d * k * gd, u0 + d * (k + 1) * gd
            out.append((_rect(c, yaw, min(ua, ub), max(ua, ub), v0, v1), zs + (k + 1) * r))

    if s["kind"] == "straight":
        flight(-L / 2 + 0.3, 1, -W / 2, W / 2, z0, R, min(0.3, (L - 0.6) / R))
    else:                                                   # switchback: two flights and a half landing
        R1, R2 = int(np.ceil(R / 2)), R - int(np.ceil(R / 2))
        Lh = min(1.4, 0.3 * L)
        gd = min(0.3, (L - Lh - 0.3) / max(R1, R2))
        zm, w = z0 + R1 * r, W / 2 - 0.05
        flight(-L / 2 + 0.3, 1, -W / 2, -W / 2 + w, z0, R1, gd)
        out.append((_rect(c, yaw, L / 2 - Lh, L / 2, -W / 2, W / 2), zm))
        flight(L / 2 - Lh, -1, W / 2 - w, W / 2, zm, R2, gd)
    out.append((_rect(c, yaw, -L / 2, -L / 2 + 0.3, -W / 2, W / 2), z0))
    return out


def hallpass_runs(cfg, grid, classes, log=print):
    root = Path(cfg["path"])
    frames = json.loads((root / "frames.json").read_text())
    origin = np.array(frames["site"]["origin_utm"], float)
    sd = _site_data(cfg.get("site_data", root / "campus" / "site_data.js"))
    res = grid.res
    slab, gap, top_h = cfg.get("slab", 0.3), cfg.get("wall_gap", 0.1), cfg.get("top_wall_h", 3.0)
    heights = {**HEIGHTS, **cfg.get("heights", {})}
    zstd_status = {"drawing": 0.05, "placeholder": 0.3, **cfg.get("z_std_by_status", {})}
    stairs_std, plan_std = cfg.get("stairs_z_std", 0.1), cfg.get("stairs_plan_z_std", 1.5)
    furn_conf = cfg.get("furniture_conf", 1.4)
    rw = int(np.ceil(cfg.get("wall_fill_m", 0.4) / 2 / res))
    door_d = cfg.get("door_depth_m", 0.5)
    lid = lambda n: classes.id(n)
    out, meta = [], {"buildings": {}}
    skipped = {}

    for b in cfg.get("buildings") or list(frames["buildings"]):
        fb = frames["buildings"][b]
        ts = fb["to_site"]
        cy, sy = np.cos(ts["yaw_rad"]), np.sin(ts["yaw_rad"])
        to_utm = lambda P: np.column_stack([cy * P[:, 0] - sy * P[:, 1] + ts["x"], sy * P[:, 0] + cy * P[:, 1] + ts["y"]]) + origin
        site_utm = lambda P: np.asarray(P, float).reshape(-1, 2) + origin
        lv = sorted(fb["levels"], key=lambda k: fb["levels"][k]["elevation_m"])
        elev = {k: float(cfg.get("elevations", {}).get(f"{b}/{k}", fb["levels"][k]["elevation_m"])) for k in lv}
        zs_floor = zstd_status.get(fb.get("elevation_status"), 0.3)
        stairs = [s for s in sd.get("stairs3d", []) if s["building"] == b]
        lifts = [L for L in sd.get("lifts", []) if L["name"].startswith(b + "_")]
        bmeta = {"to_site": ts, "placement_rms_m": fb.get("placement_rms_m"), "elevation_status": fb.get("elevation_status"),
                 "levels": {}}
        gjs = {k: json.loads((root / "buildings" / b / "floors" / f"{k}.geojson").read_text()) for k in lv
               if (root / "buildings" / b / "floors" / f"{k}.geojson").exists()}
        lv = [k for k in lv if k in gjs]
        for li, lvl in enumerate(lv):
            gj = gjs[lvl]
            fz = elev[lvl]
            wall_top = (elev[lv[li + 1]] - slab - gap) if li + 1 < len(lv) else fz + top_h
            lines, polys = {}, {}
            for f in gj["features"]:
                p, g = f["properties"], f["geometry"]
                cls, layer = p["class"], p.get("layer")
                if g["type"] == "LineString":
                    P = to_utm(np.array(g["coordinates"], float))
                    key = (cls, layer) if (cls, layer) in FULL or (cls, layer) in LOW else (cls, None)
                    lines.setdefault(key, []).append((P, bool(np.allclose(P[0], P[-1]))))
                elif g["type"] == "Polygon":
                    rings = [to_utm(np.array(r, float)) for r in g["coordinates"]]
                    polys.setdefault(cls, []).append((rings, p))
            allp = np.concatenate([P for v in lines.values() for P, _ in v] +
                                  [r[0] for v in polys.values() for r, _ in v])
            pad = 20
            g0 = np.floor(allp.min(0) / res).astype(np.int64) - pad
            W, H = (np.floor(allp.max(0) / res).astype(np.int64) + pad - g0 + 1)
            zero = lambda: np.zeros((H, W), bool)
            pm = lambda rings: poly_mask(rings[0], g0, W, H, res, rings[1:])

            def emit(mask, z_lo, z_hi, name, z_std=np.nan, conf=np.nan):
                iy, ix = np.nonzero(mask)
                if len(ix):
                    k = len(ix)
                    out.append({"gx": ix + g0[0], "gy": iy + g0[1], "z_lo": np.full(k, z_lo, float),
                                "z_hi": np.full(k, z_hi, float),
                                "label": np.full(k, lid(name) if name else NO_LABEL, np.int16),
                                "material": np.full(k, classes.material(name) if name else -1, np.int16),
                                "z_std": np.full(k, z_std), "conf": np.full(k, conf)})

            # walls (both lines of a wall drawn; closing fills between them), cleared across door openings
            full = {"wall": zero(), "rigid": zero()}
            for key, name in FULL.items():
                if key in lines:
                    full[name] |= raster_paths(lines[key], g0, W, H, res, True)
            low = {}
            for key, (item, name) in LOW.items():
                if key in lines:
                    low[item] = (raster_paths(lines[key], g0, W, H, res, True), name)
            doors = zero()
            for P, _ in lines.get(("door_opening", None), []):
                a, c = P[0], P[-1]
                L = np.linalg.norm(c - a)
                if L < 0.3:
                    continue
                doors |= poly_mask(_rect(a, np.arctan2(*(c - a)[::-1]), res, L - res, -door_d / 2, door_d / 2), g0, W, H, res)
            for name in full:
                m = full[name]
                if rw > 0 and m.any():
                    m = ndimage.binary_closing(m, disk(rw), border_value=0) | m
                full[name] = m & ~doors
            for item in low:
                low[item] = (low[item][0] & ~doors, low[item][1])

            # regions
            outline = zero()
            for rings, _ in polys.get("floor_outline", []):
                outline |= pm(rings)
            kind = lambda want: [r for c in ("room", "stair", "elevator") for r, p in polys.get(c, []) if p.get("kind") == want]
            voids, stair_rooms, shaft = zero(), zero(), zero()
            for r in kind("void"):
                voids |= pm(r)
            for r in kind("stair"):
                stair_rooms |= pm(r)
            for r in kind("elevator"):
                shaft |= pm(r)
            cars = zero()
            for rings, _ in polys.get("elevator_car", []):
                cars |= pm(rings)
            shaft |= cars
            st_lines = raster_paths(lines.get(("stair", None), []), g0, W, H, res, False)
            r3 = int(round(0.3 / res))
            stair_reg = (stair_rooms | (ndimage.binary_closing(ndimage.binary_dilation(st_lines, disk(r3)), disk(r3)) & outline)) & ~shaft

            inside = ndimage.binary_dilation(outline, disk(int(round(0.5 / res))))
            in_void = ndimage.binary_erosion(voids, disk(int(round(0.3 / res))))
            site_walls = (full["wall"] | full["rigid"]) & ~inside
            for name in full:
                full[name] &= inside & ~in_void
            for item in low:
                low[item] = (low[item][0] & ~in_void, low[item][1])
            emit(site_walls, fz - slab, fz + cfg.get("site_wall_h", 1.0), "wall")

            # slab, and the roof where the level above does not reach
            emit(outline & ~voids & ~stair_reg & ~shaft, fz - slab, fz, "floor", zs_floor)
            if li + 1 < len(lv):
                above = zero()
                for f in gjs[lv[li + 1]]["features"]:
                    if f["properties"]["class"] == "floor_outline":
                        above |= pm([to_utm(np.array(r, float)) for r in f["geometry"]["coordinates"]])
                above = ndimage.binary_dilation(above, disk(int(round(0.5 / res))))   # outline jitter between levels
                emit(outline & ~above, elev[lv[li + 1]] - slab, elev[lv[li + 1]], None, zs_floor)
            for name, m in full.items():
                emit(m, fz - slab, wall_top, name)
            for item, (m, name) in low.items():
                emit(m, fz - slab, fz + heights[item], name)
            for rings, p in polys.get("furniture", []):
                emit(pm(rings), fz, fz + float(p.get("height_m", 0.8)), "furniture", conf=furn_conf)
            for rings, _ in polys.get("ramp", []):
                emit(pm(rings), fz - 0.02, fz, "ramp", plan_std)
            emit(doors, fz - 0.02, fz, "door", zs_floor)

            # stairs: treads from stairs3d touching this level (drawn on the lower level, so each appears once)
            touch = zero()
            n_pieces = 0
            for s in stairs:
                if s["lower"] == f"{b}/{lvl}" or s["upper"] == f"{b}/{lvl}":
                    for P, zt in stair_pieces(s):
                        m = poly_mask(site_utm(P), g0, W, H, res)
                        touch |= m
                        if s["lower"] == f"{b}/{lvl}":
                            emit(m, zt - 0.2, zt, "stairs", stairs_std)
                            n_pieces += 1
            lab_reg, nreg = ndimage.label(stair_reg)
            hit = np.zeros(nreg + 1, bool)
            hit[np.unique(lab_reg[touch])] = True
            hit[0] = False
            covered = hit[lab_reg] & ~ndimage.binary_dilation(touch, disk(1))
            emit(covered, fz - 0.02, fz, "stairs", zs_floor)
            emit(stair_reg & ~hit[lab_reg], fz - 0.02, fz, "stairs", plan_std)

            # lifts: a mark on the cabin at each served level, and on elevator_car polygons
            serve = zero()
            for Lf in lifts:
                if f"{b}/{lvl}" in Lf["levels"]:
                    serve |= poly_mask(site_utm(_rect((Lf["x"], Lf["y"]), Lf["yaw"], -Lf["width"] / 2, Lf["width"] / 2,
                                                      -Lf["depth"] / 2, Lf["depth"] / 2)), g0, W, H, res)
            emit((serve | cars) & ~full["wall"], fz - 0.02, fz, "elevator", zs_floor)

            for key, v in lines.items():
                if key not in FULL and key not in LOW and key[0] not in ("door_opening", "stair"):
                    skipped[key[0]] = skipped.get(key[0], 0) + len(v)
            for c, v in polys.items():
                if c not in ("floor_outline", "room", "stair", "elevator", "elevator_car", "furniture", "ramp"):
                    skipped[c] = skipped.get(c, 0) + len(v)
            bmeta["levels"][lvl] = {"z": fz, "wall_top": round(wall_top, 3),
                                    "slab_m2": round(float((outline & ~voids & ~stair_reg & ~shaft).sum() * res * res), 1),
                                    "stair_pieces": n_pieces, "stair_regions_plan_only": int(nreg - hit[1:].sum()),
                                    "doors": len(lines.get(("door_opening", None), []))}
        meta["buildings"][b] = bmeta
        log(f"  hallpass {b}: levels {', '.join(f'{k}@{elev[k]:.2f}' for k in lv)}; status {fb.get('elevation_status')}; "
            f"placement rms {fb.get('placement_rms_m')} m; {len(stairs)} stairs3d, {len(lifts)} lifts")
    log(f"  hallpass: skipped (not geometry) {dict(sorted(skipped.items()))}")
    meta["skipped"] = skipped
    return cat_runs(out), meta
