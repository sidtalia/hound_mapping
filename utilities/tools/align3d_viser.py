#!/usr/bin/env python3
"""3D alignment check in the browser (viser): 3DEP points, OSM buildings and the bag's lidar map; drag the bag map.
usage: align3d_viser.py ALIGN.json BAG_LIDAR.npz GROUND.npz DEP.npz OSM.json OUT.json [--port 8080] [--points 400000]

Grey: 3DEP 2021 lidar points. Red, translucent: OSM building walls (3DEP ground to 3DEP roof). Coloured by height:
the bag's lidar map, placed with ALIGN (yaw, origin) and the odom tilt plane / height offset from GROUND.
Drag the gizmo (translation + yaw; it sits at the bag's start pose) or use the nudge buttons, then press Save:
OUT.json gets the new alignment in the ALIGN format plus dz (m, added to the bag's heights).
"""
import argparse
import json
import time

import numpy as np
import viser
from matplotlib.path import Path as MPath

ap = argparse.ArgumentParser()
for k in ("align", "lidar", "ground", "dep", "osm", "out"):
    ap.add_argument(k)
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--points", type=int, default=400000)
a = ap.parse_args()
A = json.load(open(a.align))
B, G, D, O = np.load(a.lidar), np.load(a.ground), np.load(a.dep), json.load(open(a.osm))
rng = np.random.default_rng(0)

# bag map in world (east, north, up; absolute 3DEP heights)
th = np.radians(A["yaw_deg"])
R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
keep = np.flatnonzero(B["count"] >= 2)
keep = rng.choice(keep, min(a.points, len(keep)), replace=False)
xyz = B["xyz"][keep].astype(np.float64)
en = xyz[:, :2] @ R2.T + A["origin_en"]
pl = G["plane"]
t_scan = G["scan_t"][0] + B["first_scan"][keep] / 9.9
z = xyz[:, 2] + float(G["z0"]) + pl[0] + en @ pl[1:] + np.interp(t_scan, G["scan_t"], G["b_smooth"])
bag = np.c_[en, z]
lo, hi = bag[:, :2].min(0) - 10, bag[:, :2].max(0) + 10
zc = np.median(z)

# pivot = the bag's first scan position region (start pose): use the median of the first-scan voxels
first = B["first_scan"][keep] < 30
pivot = np.r_[np.median(bag[first, :2], 0), zc] if first.any() else np.r_[bag[:, :2].mean(0), zc]

# 3DEP crop
m3 = (D["x_e"] > lo[0]) & (D["x_e"] < hi[0]) & (D["y_e"] > lo[1]) & (D["y_e"] < hi[1]) & (D["classification"] != 7) & (D["classification"] != 18)
dep = np.c_[D["x_e"][m3], D["y_e"][m3], D["z"][m3]]
dep_ground = D["classification"][m3] == 2

server = viser.ViserServer(port=a.port)
server.scene.set_up_direction("+z")
CAM_POS, CAM_LOOK = (-14.0, -18.0, 14.0), (0.0, 6.0, 2.0)  # south-west of the start, looking at the ECE facade / arcade


@server.on_client_connect
def _(client):
    client.camera.up_direction = (0.0, 0.0, 1.0)
    client.camera.position = CAM_POS
    client.camera.look_at = CAM_LOOK
O0 = np.r_[pivot[:2], zc]  # scene origin shift (keeps numbers small)
server.scene.add_point_cloud("/dep_ground", points=(dep[dep_ground] - O0).astype(np.float32), colors=(150, 150, 150), point_size=0.06)
server.scene.add_point_cloud("/dep_other", points=(dep[~dep_ground] - O0).astype(np.float32), colors=(90, 90, 110), point_size=0.06)

# OSM building walls
lat0, lon0, Re = A["ref_lat"], A["ref_lon"], 6378137.0
to_en = lambda lat, lon: ((lon - lon0) * np.pi / 180 * Re * np.cos(np.radians(lat0)), (lat - lat0) * np.pi / 180 * Re)
for el in O["elements"]:
    if "building" not in el.get("tags", {}) or el["type"] != "way":
        continue
    poly = np.array([to_en(g["lat"], g["lon"]) for g in el["geometry"]])
    allxy = np.c_[D["x_e"], D["y_e"]]
    inside = MPath(poly).contains_points(allxy)
    if inside.sum() < 20:
        continue
    roof = float(np.median(D["z"][inside & (D["classification"] == 1)]))
    near = MPath(poly).contains_points(allxy, radius=6.0) & ~inside & (D["classification"] == 2)
    base = float(np.percentile(D["z"][near], 10)) if near.any() else roof - 25
    V, F = [], []
    for i in range(len(poly) - 1):
        p, q = poly[i], poly[i + 1]
        k = len(V)
        V += [[*p, base], [*q, base], [*q, roof], [*p, roof]]
        F += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
    V = np.array(V) - O0
    server.scene.add_mesh_simple(f"/osm/{el['id']}", vertices=V.astype(np.float32), faces=np.array(F, np.uint32), color=(220, 60, 60),
                                 opacity=0.35, side="double")
    server.scene.add_label(f"/osm/{el['id']}_label", el["tags"].get("name", str(el["id"])), position=tuple(np.r_[poly.mean(0), roof + 2] - O0))

# bag cloud under a draggable frame at the pivot
ctrl = server.scene.add_transform_controls("/bag", scale=3.0, position=tuple(pivot - O0),
                                           rotation_limits=((0.0, 0.0), (0.0, 0.0), (-1000.0, 1000.0)))
hgt = np.clip((bag[:, 2] - np.percentile(bag[:, 2], 2)) / 6.0, 0, 1)
cols = (np.stack([255 * hgt, 140 + 80 * (1 - hgt), 255 * (1 - hgt)], 1)).astype(np.uint8)
server.scene.add_point_cloud("/bag/points", points=(bag - pivot).astype(np.float32), colors=cols, point_size=0.04)

status = server.gui.add_markdown("drag the gizmo or nudge, then Save")
step_m = server.gui.add_number("nudge (m)", initial_value=0.10, step=0.05)
step_deg = server.gui.add_number("nudge (deg)", initial_value=0.25, step=0.05)


def yaw_of(wxyz):
    w, x, y, zq = wxyz
    return np.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))


def current():
    p = np.array(ctrl.position) + O0 - pivot  # translation of the bag map (m)
    psi = yaw_of(ctrl.wxyz)
    return p, psi


def show(*_):
    p, psi = current()
    status.content = f"**delta**: E {p[0]:+.3f} m, N {p[1]:+.3f} m, up {p[2]:+.3f} m, yaw {np.degrees(psi):+.3f} deg"


ctrl.on_update(show)


def nudge(dE=0.0, dN=0.0, dZ=0.0, dyaw=0.0):
    def f(_):
        pos = np.array(ctrl.position) + [dE * step_m.value, dN * step_m.value, dZ * step_m.value]
        psi = yaw_of(ctrl.wxyz) + np.radians(dyaw * step_deg.value)
        ctrl.position = tuple(pos)
        ctrl.wxyz = (np.cos(psi / 2), 0.0, 0.0, np.sin(psi / 2))
        show()
    return f


for label, kw in (("E +", dict(dE=1)), ("E -", dict(dE=-1)), ("N +", dict(dN=1)), ("N -", dict(dN=-1)),
                  ("up +", dict(dZ=1)), ("up -", dict(dZ=-1)), ("yaw + (ccw)", dict(dyaw=1)), ("yaw - (cw)", dict(dyaw=-1))):
    server.gui.add_button(label).on_click(nudge(**kw))


def save(_):
    p, psi = current()
    Rz = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
    o_new = Rz @ (np.array(A["origin_en"]) - pivot[:2]) + pivot[:2] + p[:2]
    outd = {"yaw_deg": float(A["yaw_deg"] + np.degrees(psi)), "origin_en": [float(o_new[0]), float(o_new[1])], "dz": float(p[2]),
            "ref_lat": A["ref_lat"], "ref_lon": A["ref_lon"], "from": a.align,
            "delta": {"E": float(p[0]), "N": float(p[1]), "up": float(p[2]), "yaw_deg": float(np.degrees(psi)), "pivot_en": pivot[:2].tolist()},
            "note": f"hand-aligned in align3d_viser.py {time.strftime('%Y-%m-%d %H:%M')}"}
    json.dump(outd, open(a.out, "w"), indent=1)
    status.content = f"saved {a.out}: yaw {outd['yaw_deg']:.3f} deg, origin {np.round(o_new, 3).tolist()}, dz {p[2]:+.3f} m"
    print("SAVED", json.dumps(outd), flush=True)


server.gui.add_button("Reset").on_click(lambda _: (setattr(ctrl, "position", tuple(pivot - O0)), setattr(ctrl, "wxyz", (1.0, 0.0, 0.0, 0.0)), show()))
server.gui.add_button("Save").on_click(save)
print(f"READY http://localhost:{a.port}  ({len(bag)} bag points, {len(dep)} 3DEP points)", flush=True)
while True:
    time.sleep(1.0)
