#!/usr/bin/env python3
"""Floor classes from an OSM extract (Overpass JSON, 'out body geom'), rasterised in UTM 10N, and checked against the
live mapper's floor classes from a dora run's frames/*_mask.npz.
usage: osm_semantics.py OSM.json FRAMES_DIR OUT_PREFIX [--res 0.1] [--xyz-yaw tx ty tz yaw]

Raster classes (later rules paint over earlier ones): grass areas, flowerbed/shrubbery (mulch), gravel, parking and
highway areas (road), roads (lines buffered by width), footways/paths/cycleways (sidewalk), crossings (crosswalk),
steps (stairs), water. Lines without a width tag use DEFAULT_W. Inner rings of multipolygons are not cut out.
Live side: every cell with observed == 255 in every frame votes the first set floor bit (same order as map_video.py);
majority per raster cell. Writes OUT_PREFIX.npz (raster), OUT_PREFIX.png (side by side + trail) and prints a confusion
table (rows OSM, columns live)."""
import argparse
import glob
import json

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer

ap = argparse.ArgumentParser()
ap.add_argument("osm"), ap.add_argument("frames"), ap.add_argument("out")
ap.add_argument("--res", type=float, default=0.1)
ap.add_argument("--xyz-yaw", type=float, nargs=4, default=[-97.9003, 9.5923, -37.9365, -1.263837])
ap.add_argument("--store-origin", type=float, nargs=2, default=[552032.0, 5277920.0], help="E0 N0 of the column store")
ap.add_argument("--region", type=float, nargs=4, default=[551940, 5277828, 552380, 5278172])
a = ap.parse_args()

CLASSES = ["none", "road", "sidewalk", "crosswalk", "stairs", "grass", "mulch", "gravel", "water", "floor"]
CID = {c: i for i, c in enumerate(CLASSES)}
RGB = {"none": (40, 40, 40), "road": (85, 85, 95), "sidewalk": (190, 185, 170), "crosswalk": (245, 245, 245),
       "stairs": (235, 140, 30), "grass": (80, 160, 60), "mulch": (120, 75, 45), "gravel": (165, 150, 120),
       "water": (60, 120, 210), "floor": (215, 190, 145)}
DEFAULT_W = {"footway": 2.5, "path": 2.0, "cycleway": 2.5, "pedestrian": 6.0, "steps": 3.0, "service": 5.0,
             "unclassified": 7.0, "residential": 7.0, "living_street": 6.0, "tertiary": 9.0, "secondary": 11.0,
             "primary": 14.0, "primary_link": 7.0, "secondary_link": 7.0}
ROADS = {"service", "unclassified", "residential", "living_street", "tertiary", "secondary", "primary", "primary_link",
         "secondary_link"}
E0r, N0r, E1r, N1r = a.region
nx, ny = int(round((E1r - E0r) / a.res)), int(round((N1r - N0r) / a.res))
tr = Transformer.from_crs(4326, 32610, always_xy=True)


def to_px(geom):
    lon = np.array([g["lon"] for g in geom])
    lat = np.array([g["lat"] for g in geom])
    e, n = tr.transform(lon, lat)
    return list(zip((e - E0r) / a.res, (N1r - n) / a.res))  # image row 0 = north


def width_m(t, default):
    try:
        return float(str(t.get("width", "")).split()[0])
    except (ValueError, IndexError):
        return default


def area_class(t):
    if t.get("landuse") in ("grass", "meadow", "village_green") or t.get("leisure") in ("park", "garden") \
            or t.get("natural") in ("grassland", "heath") or t.get("surface") == "grass":
        return "grass"
    if t.get("landuse") == "flowerbed" or t.get("natural") == "shrubbery":
        return "mulch"
    if t.get("natural") == "water" or t.get("amenity") == "fountain":
        return "water"
    if t.get("amenity") == "parking" or "area:highway" in t or (t.get("highway") in ROADS and t.get("area") == "yes"):
        return "road" if t.get("area:highway", "road") not in ("footway", "pedestrian") else "sidewalk"
    if t.get("highway") in ("pedestrian", "footway") and t.get("area") == "yes":
        return "sidewalk"
    if t.get("surface") in ("gravel", "fine_gravel") and t.get("area") == "yes":
        return "gravel"
    return None


osm = json.load(open(a.osm))["elements"]
img = Image.new("L", (nx, ny), 0)
dr = ImageDraw.Draw(img)
layers = {k: [] for k in ("area", "road", "walk", "cross", "steps")}
for el in osm:
    t = el.get("tags", {})
    rings = [el["geometry"]] if el["type"] == "way" and "geometry" in el else \
        [m["geometry"] for m in el.get("members", []) if m.get("role") == "outer" and "geometry" in m]
    for g in rings:
        closed = len(g) > 3 and g[0]["lat"] == g[-1]["lat"] and g[0]["lon"] == g[-1]["lon"]
        ac = area_class(t) if (closed or el["type"] == "relation") else None
        hw = t.get("highway")
        if ac:
            layers["area"].append((ac, to_px(g)))
        elif hw in ROADS:
            layers["road"].append((width_m(t, DEFAULT_W[hw]), to_px(g)))
        elif hw in ("footway", "path", "cycleway", "pedestrian"):
            key = "cross" if t.get("footway") == "crossing" else "walk"
            layers[key].append((width_m(t, DEFAULT_W[hw]), to_px(g)))
        elif hw == "steps":
            layers["steps"].append((width_m(t, DEFAULT_W["steps"]), to_px(g)))
order = ["grass", "mulch", "gravel", "water", "sidewalk", "road"]
for c in order:  # areas: soft first, paved areas on top
    for ac, p in layers["area"]:
        if ac == c and len(p) > 2:
            dr.polygon(p, fill=CID[c])
for key, c in (("road", "road"), ("walk", "sidewalk"), ("cross", "crosswalk"), ("steps", "stairs")):
    for w, p in layers[key]:
        wp = max(1, int(round(w / a.res)))
        dr.line(p, fill=CID[c], width=wp, joint="curve")
        r = wp / 2
        for x, y in (p[0], p[-1]):
            dr.ellipse([x - r, y - r, x + r, y + r], fill=CID[c])
osm_r = np.array(img)  # [ny, nx], row 0 north

# ---------------------------------------------------------------- live votes
LIVE_ORDER = ["stairs", "crosswalk", "curb_ramp", "ramp", "curb", "road", "sidewalk", "floor", "carpet", "water",
              "grass", "tall_grass", "mulch", "dirt", "gravel"]
TO_CLS = {"curb_ramp": "sidewalk", "ramp": "sidewalk", "curb": "sidewalk", "carpet": "floor", "tall_grass": "grass",
          "dirt": "mulch"}
tx, ty, _, yaw = a.xyz_yaw
c, s = np.cos(yaw), np.sin(yaw)
votes = np.zeros((len(CLASSES), ny, nx), np.int32)
trail = []
files = sorted(glob.glob(f"{a.frames}/*_mask.npz"))
for f in files[::2]:
    d = np.load(f)
    outs = [str(o) for o in d["outputs"]]
    word = d["word"].astype(np.uint64)
    live = d["observed"] == 255
    o = d["origin"]
    H, W = live.shape
    cls = np.zeros((H, W), np.int16)
    done = ~live
    for k in LIVE_ORDER:
        if f"{k}@floor" not in outs:
            continue
        b = np.uint64(outs.index(f"{k}@floor"))
        m = ~done & (((word >> b) & np.uint64(1)) == 1)
        cls[m] = CID[TO_CLS.get(k, k)]
        done |= m
    iy, ix = np.nonzero(cls > 0)
    x, y = o[0] + (ix + 0.5) * 0.05, o[1] + (iy + 0.5) * 0.05
    dx, dy = x - tx, y - ty
    E = a.store_origin[0] + c * dx + s * dy
    N = a.store_origin[1] - s * dx + c * dy
    cx, cy = ((E - E0r) / a.res).astype(int), ((N1r - N) / a.res).astype(int)
    ok = (cx >= 0) & (cy >= 0) & (cx < nx) & (cy < ny)
    np.add.at(votes, (cls[iy[ok], ix[ok]], cy[ok], cx[ok]), 1)
    rx, ry = o[0] + W * 0.025, o[1] + H * 0.025
    trail.append(((a.store_origin[0] + c * (rx - tx) + s * (ry - ty) - E0r) / a.res,
                  (N1r - (a.store_origin[1] - s * (rx - tx) + c * (ry - ty))) / a.res))
live_r = np.where(votes.sum(0) > 0, votes.argmax(0), 0)

# ---------------------------------------------------------------- report
both = (live_r > 0)
print(f"OSM raster {nx}x{ny} @ {a.res} m; classed {np.mean(osm_r > 0) * 100:.1f} % of the region")
print("live-classed cells:", int(both.sum()), " of which OSM has a class:", f"{np.mean(osm_r[both] > 0) * 100:.1f} %")
used = [i for i in range(1, len(CLASSES)) if (live_r == i).any() or (osm_r[both] == i).any()]
hdr = "OSM \\ live".ljust(12) + "".join(CLASSES[j][:9].rjust(10) for j in used) + "      n"
print(hdr)
for i in [0] + used:
    m = both & (osm_r == i)
    if not m.any():
        continue
    row = [np.mean(live_r[m] == j) * 100 for j in used]
    print(CLASSES[i][:11].ljust(12) + "".join(f"{v:9.1f}%" for v in row) + f" {int(m.sum()):6d}")
pal = np.array([RGB[k] for k in CLASSES], np.uint8)
L, R = pal[osm_r], pal[live_r]
R[~both] = (20, 20, 20)
canvas = Image.fromarray(np.concatenate([L, np.full((ny, 20, 3), 255, np.uint8), R], 1))
d2 = ImageDraw.Draw(canvas)
for off in (0, nx + 20):
    d2.line([(x + off, y) for x, y in trail], fill=(255, 0, 0), width=6)
canvas = canvas.resize((canvas.width // 3, canvas.height // 3), Image.NEAREST)
canvas.save(a.out + ".png")
np.savez_compressed(a.out + ".npz", osm=osm_r, live=live_r, classes=np.array(CLASSES), res=a.res, region=np.array(a.region))
print("wrote", a.out + ".png")
