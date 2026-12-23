#!/usr/bin/env python3
"""Checks for prior_tiles: IFC / DXF / mesh / HallPass readers, height slicer, per-pixel priority, tile streaming.
Synthetic inputs only (no private data in tests): a 2-storey IFC building (mm units, IfcMapConversion rotated 30 deg) with a
door, stairs and an elevator; a DXF plan in feet; a glTF (y-up) mesh; a 2-level HallPass building; an airborne
lidar point cloud (roof, canopy with a trunk, low wall, shrub). Writes into a temp dir.
usage: python utilities/self_test/check_prior_tiles.py [--keep DIR]   (exit 1 if a check fails)"""
import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[2]              # repo root (data/ is git-ignored)
from hound_prior_build.builder import build  # noqa: E402
from hound_prior.classes import DEFAULT as CLASSES_DEFAULT, Classes  # noqa: E402
from hound_prior.columns import ColumnTile, from_runs  # noqa: E402
from hound_prior.grid import TileGrid  # noqa: E402
from hound_prior.loader import TileLoader  # noqa: E402
from hound_prior.slicer import SliceParams, slice_tile  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--keep", default=None)
args = ap.parse_args()
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name:58s} {detail}")
    if not ok:
        fails.append(name)


_td = None if args.keep else tempfile.TemporaryDirectory(prefix="prior_tiles_", dir=(HERE / "data").mkdir(exist_ok=True) or HERE / "data")
tmp = Path(args.keep or _td.name)
tmp.mkdir(parents=True, exist_ok=True)
CL = Classes()
GRID = TileGrid(32610, 32.0, 0.05)
E_B, N_B, Z_B, YAW = 552005.0, 5277610.0, 40.0, 30.0          # building origin (UTM 10N), datum height, rotation
P = SliceParams(-2.0, 2.0, 0.5, 0.05, "mapper")                 # the hound's mapper params (soft_full_x1_2hz)


def model_to_utm(x, y):
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    return E_B + c * x - s * y, N_B + s * x + c * y


# ---------------------------------------------------------------- synthetic IFC
def make_ifc(path):
    import ifcopenshell
    import ifcopenshell.api as api
    f = ifcopenshell.file(schema="IFC4")
    proj = api.run("root.create_entity", f, ifc_class="IfcProject", name="test")
    api.run("unit.assign_unit", f)                              # millimetres
    ctx = api.run("context.add_context", f, context_type="Model")
    body = api.run("context.add_context", f, context_type="Model", context_identifier="Body",
                   target_view="MODEL_VIEW", parent=ctx)
    site = api.run("root.create_entity", f, ifc_class="IfcSite", name="site")
    bld = api.run("root.create_entity", f, ifc_class="IfcBuilding", name="bld")
    api.run("aggregate.assign_object", f, relating_object=proj, products=[site])
    api.run("aggregate.assign_object", f, relating_object=site, products=[bld])
    storeys = []
    for k, z in enumerate((0.0, 3.5)):
        st = api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name=f"L{k + 1}")
        api.run("aggregate.assign_object", f, relating_object=bld, products=[st])
        M = np.eye(4)
        M[2, 3] = z
        api.run("geometry.edit_object_placement", f, product=st, matrix=M)
        storeys.append(st)
    crs = f.createIfcProjectedCRS(Name="EPSG:32610")
    f.createIfcMapConversion(SourceCRS=ctx, TargetCRS=crs, Eastings=E_B, Northings=N_B, OrthogonalHeight=Z_B,
                             XAxisAbscissa=math.cos(math.radians(YAW)), XAxisOrdinate=math.sin(math.radians(YAW)),
                             Scale=0.001)

    def place(el, x, y, z, st, yaw=0.0):
        M = np.eye(4)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        M[:2, :2] = [[c, -s], [s, c]]
        M[:3, 3] = [x, y, z]
        api.run("geometry.edit_object_placement", f, product=el, matrix=M)
        api.run("spatial.assign_container", f, relating_structure=st, products=[el])

    def box(cls, x0, y0, z0, lx, ly, lz, st, name=None, predefined=None):
        el = api.run("root.create_entity", f, ifc_class=cls, name=name or cls, predefined_type=predefined)
        rep = api.run("geometry.add_wall_representation", f, context=body, length=lx, height=lz, thickness=ly)
        api.run("geometry.assign_representation", f, product=el, representation=rep)
        place(el, x0, y0, z0, st)
        return el

    L1, L2 = storeys
    box("IfcSlab", 0, 0, -0.3, 12, 8, 0.3, L1, "slab1")
    for (x0, y0, lx, ly) in ((0, 0, 12, 1), (0, 1, 8, 3), (11, 1, 1, 3), (0, 4, 1, 4), (1, 4, 2, 1), (1, 7, 2, 1),
                             (3, 4, 9, 4)):                     # slab 2 around a stairwell and the elevator shaft
        box("IfcSlab", x0, y0, 3.2, lx, ly, 0.3, L2, "slab2")
    for z0, st in ((0.0, L1), (3.5, L2)):
        box("IfcWall", 0, 0, z0, 12, 0.2, 3.2, st, "south") if z0 > 0 else None
        box("IfcWall", 0, 7.8, z0, 12, 0.2, 3.2, st, "north")
        box("IfcWall", 0, 0.2, z0, 0.2, 7.6, 3.2, st, "west")
        box("IfcWall", 11.8, 0.2, z0, 0.2, 7.6, 3.2, st, "east")
    # storey-1 south wall in two pieces around a 1 m door opening at x 5..6; door leaf drawn closed in the gap
    box("IfcWall", 0, 0, 0, 5, 0.2, 3.2, L1, "south_a")
    box("IfcWall", 6, 0, 0, 6, 0.2, 3.2, L1, "south_b")
    box("IfcWall", 5, 0, 2.1, 1, 0.2, 1.1, L1, "lintel")
    box("IfcDoor", 5, 0.075, 0, 1, 0.05, 2.1, L1, "door")
    for k in range(10):                                         # stairs: 10 risers of 0.35 m, treads 0.3 m, y 1..4
        box("IfcStairFlight", 8, 1 + 0.3 * k, 0, 3, 0.3, 0.35 * (k + 1), L1, f"step{k}")
    box("IfcTransportElement", 1, 5, 0, 2, 2, 2.5, L1, "elevator", "ELEVATOR")
    box("IfcFurniture", 3, 2, 0, 1.5, 0.8, 0.75, L1, "table")
    f.write(str(path))


def cell_of(tile_set, x, y, Eoff=0.0):
    """(key, row, col) of a model point."""
    E, N = model_to_utm(x, y)
    key = GRID.key(E, N)
    E0, N0 = GRID.origin(key)
    return key, int((N - N0) // GRID.res), int((E - E0) // GRID.res)


def at(slices, x, y):
    key, r, c = cell_of(None, x, y)
    S = slices[key]
    return {k: (v[r, c] if hasattr(v, "shape") and v.ndim == 2 else v) for k, v in S.items()}


ifc_path = tmp / "synthetic.ifc"
make_ifc(ifc_path)
cfg = {
    "grid": {"epsg": 32610, "tile_m": 32.0, "res": 0.05},
    "root": str(tmp / "tiles"),
    "classes": "default",
    "slice": {"z_min_rel": -2.0, "z_max_rel": 2.0, "robot_height": 0.5, "step": 0.05, "rule": "mapper"},
    "priority": {"geometry": ["cad", "dem"], "semantics": ["dem", "cad"], "material": ["cad", "dem"]},
    "semantic_z_tol": 0.3,
    "sources": [{"name": "cad", "type": "ifc", "path": str(ifc_path), "conf": 4.6, "z_std": 0.03}],
}
yaml.safe_dump(cfg, open(tmp / "tiles.yaml", "w"))
build(tmp / "tiles.yaml", log=lambda s: print("   ", s))
root = Path(cfg["root"])
cad = {tuple(int(v) for v in p.stem.split("_")): ColumnTile.load(p) for p in (root / "cad").glob("*.npz")}
check("ifc: tiles written", len(cad) >= 1, f"{len(cad)} tiles")
idx = yaml.safe_load(open(root / "cad" / "index.yaml"))
check("ifc: georef from IfcMapConversion", idx["meta"]["georef"]["from"] == "IfcMapConversion",
      str({k: idx["meta"]["georef"][k] for k in ("E0", "N0", "yaw_deg", "scale")}))
check("ifc: storey heights 40.0 / 43.5", [round(z, 2) for _, z in idx["meta"]["storeys"]] == [40.0, 43.5],
      str(idx["meta"]["storeys"]))

s1 = {k: slice_tile(t, Z_B + 0.4, P) for k, t in cad.items()}
s2 = {k: slice_tile(t, Z_B + 3.5 + 0.4, P) for k, t in cad.items()}
lab = lambda d: CL.items[int(d["label"])]["name"] if d["label"] != 255 else "none"
lethal = lambda d: bool(CL.lethal[d["label"]] or d["blocked"])

d = at(s1, 4.0, 5.0)
check("L1 floor: elev 40.00, floor, free", d["found"] and abs(d["elev"] - 40.0) < 0.02 and lab(d) == "floor" and not lethal(d),
      f"elev {d['elev']:.3f} {lab(d)}")
d = at(s1, 0.1, 4.0)
check("L1 exterior wall: lethal", d["found"] and lethal(d), f"{lab(d)} elev {d['elev']:.2f} blocked {d['blocked']}")
d = at(s1, 5.5, 0.1)
check("L1 door, mapper rule: lintel (2.1 m) inside the window -> blocked", d["blocked"], f"{lab(d)} elev {d['elev']:.3f}")
sc1 = {k: slice_tile(t, Z_B + 0.4, SliceParams(-2.0, 2.0, 0.5, 0.05, "clearance")) for k, t in cad.items()}
d = at(sc1, 5.5, 0.1)
check("L1 door, clearance rule: door, free, elev 40.0", lab(d) == "door" and not lethal(d) and abs(d["elev"] - 40.0) < 0.03,
      f"{lab(d)} elev {d['elev']:.3f}")
d = at(s1, 4.5, 0.1)
check("L1 wall beside the door: lethal", lethal(d), lab(d))
for k in (0, 3, 5):
    d = at(s1, 9.5, 1 + 0.3 * k + 0.15)
    check(f"L1 stairs step {k}: stairs, elev {40 + 0.35 * (k + 1):.2f}, not lethal",
          lab(d) == "stairs" and abs(d["elev"] - (40 + 0.35 * (k + 1))) < 0.02 and not lethal(d),
          f"{lab(d)} elev {d['elev']:.3f}")
d = at(s1, 9.5, 1 + 0.3 * 8 + 0.15)
check("L1 stairs above the window (2.4 m): blocked", d["blocked"], f"elev {d['elev']:.2f}")
d = at(s1, 2.0, 6.0)
check("L1 elevator: elevator, elev 40.0, free", lab(d) == "elevator" and abs(d["elev"] - 40.0) < 0.03 and not lethal(d),
      f"{lab(d)} elev {d['elev']:.3f}")
d = at(s1, 3.7, 2.4)
check("L1 table: furniture, lethal (top 40.75)", lab(d) == "furniture" and lethal(d) and abs(d["elev"] - 40.75) < 0.02,
      f"{lab(d)} elev {d['elev']:.3f}")
d = at(s2, 4.0, 5.0)
check("L2 floor: elev 43.50", abs(d["elev"] - 43.5) < 0.02 and lab(d) == "floor", f"elev {d['elev']:.3f}")
d = at(s2, 2.0, 6.0)
check("L2 elevator landing: elevator at 43.50", lab(d) == "elevator" and abs(d["elev"] - 43.5) < 0.03,
      f"{lab(d)} elev {d['elev']:.3f}")
d = at(s2, 9.5, 1 + 0.3 * 9 + 0.15)
check("L2 top step: stairs at 43.50", lab(d) == "stairs" and abs(d["elev"] - 43.5) < 0.02, f"{lab(d)} elev {d['elev']:.3f}")
d = at(s2, 0.1, 4.0)
check("L2 exterior wall: lethal", lethal(d), lab(d))
d = at(s1, 14.0, 4.0)
check("outside the building: no prior", not d["found"], "")

# ---------------------------------------------------------------- slicer rules on a hand-made column
n = GRID.n
t = from_runs((0, 0), n, "x", [0, 0, 1, 1, 2], [-0.3, 2.3, -0.3, 0.72, 2.0], [0.0, 2.6, 0.0, 0.75, 5.0], 0.03,
              [CL.id("floor"), CL.id("ceiling"), CL.id("floor"), CL.id("furniture"), CL.id("wall")], 4.6, 0, CL.rank)
for rule, want in (("mapper", (2.4, 0.75, 2.4)), ("clearance", (0.0, 0.75, 2.4))):
    Pp = SliceParams(-2.0, 2.0, 0.5, 0.05, rule)
    S = slice_tile(t, 0.4, Pp)
    got = (S["elev"][0, 0], S["elev"][0, 1], S["elev"][0, 2])
    check(f"rule {rule}: low ceiling / table / tall wall -> {want}", np.allclose(got, want, atol=1e-4),
          f"{tuple(round(float(g), 3) for g in got)} blocked {[bool(S['blocked'][0, i]) for i in range(3)]}")

# ---------------------------------------------------------------- per-pixel priority with a DEM source
k0 = cell_of(None, 6, 4)[0]
dem_tiles = {}
for key in cad:
    cells = np.arange(n * n)
    dem_tiles[key] = from_runs(key, n, "dem", cells, Z_B + 0.1, Z_B + 0.2, 0.1, CL.id("ground"), 2.3, 1, CL.rank)
    (root / "dem").mkdir(exist_ok=True)
    dem_tiles[key].save(root / "dem" / f"{key[0]}_{key[1]}.npz")
ts = yaml.safe_load(open(root / "tileset.yaml"))
ts["sources"] = ["cad", "dem"]
yaml.safe_dump(ts, open(root / "tileset.yaml", "w"))
L = TileLoader(root)
Ec, Nc = model_to_utm(6, 4)
L.update(Ec, Nc, wait=True)
w = L.window(Z_B + 0.4)


def wat(w, x, y):
    E, N = model_to_utm(x, y)
    r, c = int((N - w["N0"]) // w["res"]), int((E - w["E0"]) // w["res"])
    return {k: (v[r, c] if isinstance(v, np.ndarray) and v.ndim == 2 else None) for k, v in w.items()}


src = w["sources"]
d = wat(w, 4.0, 5.0)
check("compose L1 inside: geometry from cad (40.0)", src[d["win_geometry"]] == "cad" and abs(d["elev"] - 40.0) < 0.02,
      f"{src[d['win_geometry']]} {d['elev']:.3f}")
check("compose L1 inside: semantics from dem (within 0.3 m, listed first)", src[d["win_semantics"]] == "dem", src[d["win_semantics"]])
d = wat(w, 9.5, 1 + 0.3 * 3 + 0.15)
# conf 4.6 nats is capped at +64 / 32 = 2.0 nats so that live evidence can always win
check("compose stairs: dem 1.2 m below -> cad keeps 'stairs'", CL.items[d["label"]]["name"] == "stairs" and d["stairs_logodds"] == 2.0,
      f"{CL.items[d['label']]['name']} stairs_logodds {d['stairs_logodds']:.1f}")
K = CL.concepts.index


def bits_at(w, x, y):
    E, N = model_to_utm(x, y)
    return w["bits_logodds"][:, int((N - w["N0"]) // w["res"]), int((E - w["E0"]) // w["res"])]


b = bits_at(w, 9.5, 1 + 0.3 * 3 + 0.15)
check("bits stairs: +stairs, -ramp/-grass, 0 for what the prior does not know (person, bike_rack, carpet)",
      b[K("stairs")] == 64 and b[K("ramp")] < 0 and b[K("grass")] < 0
      and b[K("person")] == 0 and b[K("bike_rack")] == 0 and b[K("carpet")] == 0,
      f"stairs {b[K('stairs')]} ramp {b[K('ramp')]} grass {b[K('grass')]} person {b[K('person')]}")
b = bits_at(w, 14.0, 4.0)
check("bits outside grass (material vote): +grass 74 (2.3 nats * 32) capped at 64, -sidewalk -74, 0 tall_grass",
      b[K("grass")] == 64 and b[K("sidewalk")] == -74 and b[K("tall_grass")] == 0,
      f"grass {b[K('grass')]} sidewalk {b[K('sidewalk')]} tall_grass {b[K('tall_grass')]}")
check("prior cap [-110, +64]: live at its clamp (-64 / +111, bit = log-odds > 0) overrules any prior",
      (CL.prior_lo, CL.prior_hi) == (-110, 64) and CL.prior_hi + (-64) <= 0 and CL.prior_lo + 111 > 0,
      f"{CL.prior_lo} {CL.prior_hi}")
lo_all = w["bits_logodds"].astype(int)
check("prior cap holds over the whole window", lo_all.min() >= -110 and lo_all.max() <= 64, f"{lo_all.min()} {lo_all.max()}")
v5 = [l.split("\t")[0] for l in """paved road\tpaved walkway\tzebra crossing\tkerb\tcurb ramp\taccess ramp\tcrushed stone
dirt trail\tmuddy path\tsandy ground\tmulch bed\tgrass\tlong grass\twater\ttiled floor\tarea rug\tsteps\tmoving staircase
wall\tceiling\tlarge window\tchain-link fence\tmetal railing\tconcrete pillar\tdouble door\tglass doors\televator
fence gate\tdoor handle\tpush button\ttrees\tslender trunk\tgreen bush\tpotted plant\tlog\tlarge rock\tclouds\tperson
bicycle\tscooter\tcar\ttruck\tbus\tdog\tlight pole\tstreet lamp\ttraffic sign\tsignboard\ttraffic light\ttraffic cone
bollard\tpark bench\tgarbage bin\trow of metal hoops\tchair\tcoffee table\tcouch\tshelving unit\tstorage cabinet
reception desk\tstorage box\ttrolley\twhiteboard\tlight switch""".replace("\n", "\t").split("\t")]
idx = CL.bit_index(v5)
check("bit_index: the 64 v5 phrases are concepts 0..63 in order", len(v5) == 64 and (idx == np.arange(64)).all(), str(idx))
idx = CL.bit_index(["shelf", "Tree Trunk", "bike rack", "skateboard"])
check("bit_index: old phrases resolve, unknown phrase gets no prior",
      list(idx) == [K("shelf"), K("tree_trunk"), K("bike_rack"), -1], str(idx))
d = wat(w, 14.0, 4.0)
check("compose outside: dem (40.2), grass log-odds +2.3", src[d["win_geometry"]] == "dem" and abs(d["elev"] - 40.2) < 1e-3
      and abs(d["grass_logodds"] - 2.3) < 1e-3, f"{src[d['win_geometry']]} {d['elev']:.3f} grass {d['grass_logodds']:.2f}")
w2 = L.window(Z_B + 3.9)
d = wat(w2, 14.0, 4.0)
check("compose L2 outside: ground 3.7 m below -> no prior", d["win_geometry"] == -1, str(d["win_geometry"]))
d = wat(w2, 4.0, 5.0)
check("compose L2 inside: cad floor 43.5", abs(d["elev"] - 43.5) < 0.02, f"{d['elev']:.3f}")
L.close()

# ---------------------------------------------------------------- DXF plan (feet)
import ezdxf  # noqa: E402
doc = ezdxf.new(units=2)
msp = doc.modelspace()
for lay in ("A-WALL", "A-DOOR", "A-FLOR-STRS", "A-FLOR-EVTR", "A-ANNO-TEXT"):
    doc.layers.add(lay)
W_, H_, t_ = 40.0, 26.0, 0.66
outer = [(0, 0), (W_, 0), (W_, H_), (0, H_)]
inner = [(t_, t_), (W_ - t_, t_), (W_ - t_, H_ - t_), (t_, H_ - t_)]
# south wall with a 3 ft door gap at x 18..21: draw walls as segments
segs = [((0, 0), (18, 0)), ((21, 0), (W_, 0)), ((W_, 0), (W_, H_)), ((W_, H_), (0, H_)), ((0, H_), (0, 0)),
        ((t_, t_), (18, t_)), ((21, t_), (W_ - t_, t_)), ((W_ - t_, t_), (W_ - t_, H_ - t_)),
        ((W_ - t_, H_ - t_), (t_, H_ - t_)), ((t_, H_ - t_), (t_, t_)), ((18, 0), (18, t_)), ((21, 0), (21, t_))]
for a_, b_ in segs:
    msp.add_line(a_, b_, dxfattribs={"layer": "A-WALL"})
msp.add_line((18, t_), (18, t_ + 3), dxfattribs={"layer": "A-DOOR"})
msp.add_arc((18, t_), 3, 0, 90, dxfattribs={"layer": "A-DOOR"})
msp.add_lwpolyline([(30, 4), (36, 4), (36, 14), (30, 14)], close=True, dxfattribs={"layer": "A-FLOR-STRS"})
msp.add_lwpolyline([(3, 18), (9, 18), (9, 24), (3, 24)], close=True, dxfattribs={"layer": "A-FLOR-EVTR"})
msp.add_text("LOBBY", dxfattribs={"layer": "A-ANNO-TEXT"}).set_placement((10, 10))
doc.saveas(tmp / "plan.dxf")
E_D, N_D = 552100.0, 5277700.0
cfg2 = {**cfg, "root": str(tmp / "tiles_dxf"), "priority": {"geometry": ["plan"], "semantics": ["plan"], "material": ["plan"]},
        "sources": [{"name": "plan", "type": "dxf", "files": [{"path": str(tmp / "plan.dxf"), "floor_z": 43.5}],
                     "height": 3.0, "georef": {"E0": E_D, "N0": N_D, "yaw_deg": 0.0}, "conf": 4.6,
                     "z_std": {"default": 0.03, "stairs": 1.5}}]}
yaml.safe_dump(cfg2, open(tmp / "tiles_dxf.yaml", "w"))
logs = []
build(tmp / "tiles_dxf.yaml", log=lambda s: (logs.append(s), print("   ", s)))
check("dxf: annotation layer ignored and listed", any("A-ANNO-TEXT" in s for s in logs))
pl = {tuple(int(v) for v in p.stem.split("_")): ColumnTile.load(p) for p in (Path(cfg2["root"]) / "plan").glob("*.npz")}
sp = {k: slice_tile(tt, 43.9, P) for k, tt in pl.items()}


def dat(xf, yf):
    E, N = E_D + xf * 0.3048, N_D + yf * 0.3048
    key = GRID.key(E, N)
    E0, N0 = GRID.origin(key)
    S = sp[key]
    r, c = int((N - N0) // GRID.res), int((E - E0) // GRID.res)
    return {k: v[r, c] for k, v in S.items()}


d = dat(12, 12)
check("dxf: room floor at 43.5 (feet -> m)", d["found"] and abs(d["elev"] - 43.5) < 1e-3 and lab(d) == "floor", f"{lab(d)} {d['elev']:.3f}")
d = dat(0.33, 12)
check("dxf: wall lethal", lethal(d), f"{lab(d)} {d['elev']:.2f}")
d = dat(19.5, 0.55)
check("dxf: door gap, inner half: floor, free", d["found"] and not lethal(d), f"{lab(d)} {d['elev']:.2f}")
blk = [lethal(dat(19.5, y)) for y in np.linspace(-0.3, 1.0, 14)]
check("dxf: door gap: no lethal cell across the wall", not any(blk), str(blk))
d = dat(33, 9)
check("dxf: stairs region labelled stairs, z_std 1.5", lab(d) == "stairs" and abs(d["elev_std"] - 1.5) < 1e-2, f"{lab(d)} std {d['elev_std']:.2f}")
d = dat(6, 21)
check("dxf: elevator region labelled elevator", lab(d) == "elevator", lab(d))
d = dat(-5, 12)
check("dxf: outside the footprint: no prior", not d["found"], "")

# ---------------------------------------------------------------- glTF mesh (y-up)
import trimesh  # noqa: E402
scene = trimesh.Scene()
Ry = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)   # z-up -> y-up for export


def add(name, ext, centre):
    m = trimesh.creation.box(extents=ext)
    m.apply_translation(centre)
    m.apply_transform(Ry)
    scene.add_geometry(m, node_name=name, geom_name=name)


add("floor_slab", (10, 10, 0.2), (5, 5, -0.1))
add("wall_west", (0.2, 10, 3), (0.1, 5, 1.5))
for k in range(4):
    add(f"stair_step_{k}", (2, 0.3, 0.2 * (k + 1)), (7, 2 + 0.3 * k + 0.15, 0.1 * (k + 1)))
add("elevator_car", (2, 2, 2.4), (2, 8, 1.2))
scene.export(tmp / "bld.glb")
E_M, N_M = 552200.0, 5277800.0
cfg3 = {**cfg, "root": str(tmp / "tiles_mesh"), "priority": {"geometry": ["scan"], "semantics": ["scan"], "material": ["scan"]},
        "sources": [{"name": "scan", "type": "mesh", "path": str(tmp / "bld.glb"),
                     "georef": {"E0": E_M, "N0": N_M, "z0": 40.0, "yaw_deg": 0.0}, "storeys": [40.0],
                     "label_map": [["(?i)stair", "stairs"], ["(?i)wall", "wall"], ["(?i)floor", "floor"], ["(?i)elev", "elevator"]],
                     "conf": 3.0}]}
yaml.safe_dump(cfg3, open(tmp / "tiles_mesh.yaml", "w"))
build(tmp / "tiles_mesh.yaml", log=lambda s: print("   ", s))
ms = {tuple(int(v) for v in p.stem.split("_")): ColumnTile.load(p) for p in (Path(cfg3["root"]) / "scan").glob("*.npz")}
smm = {k: slice_tile(tt, 40.4, P) for k, tt in ms.items()}


def mat_(x, y):
    E, N = E_M + x, N_M + y
    key = GRID.key(E, N)
    E0, N0 = GRID.origin(key)
    r, c = int((N - N0) // GRID.res), int((E - E0) // GRID.res)
    return {k: v[r, c] for k, v in smm[key].items()}


d = mat_(5, 5)
check("mesh: y-up floor at 40.0", d["found"] and abs(d["elev"] - 40.0) < 0.02 and lab(d) == "floor", f"{lab(d)} {d['elev']:.3f}")
d = mat_(7, 2 + 0.3 * 2 + 0.15)
check("mesh: stair step 2 at 40.6, stairs", lab(d) == "stairs" and abs(d["elev"] - 40.6) < 0.02, f"{lab(d)} {d['elev']:.3f}")
d = mat_(0.1, 5)
check("mesh: wall lethal", lethal(d), lab(d))
d = mat_(2, 8)
check("mesh: elevator node -> elevator mark at 40.0", lab(d) == "elevator" and abs(d["elev"] - 40.0) < 0.03, f"{lab(d)} {d['elev']:.3f}")

# ---------------------------------------------------------------- HallPass (floors/*.geojson + frames.json + site_data.js)
HP_ORG, HP_T, HP_YAW = (552000.0, 5277700.0), (10.0, 20.0), math.radians(30.0)


def hp_site(x, y):
    c, s = math.cos(HP_YAW), math.sin(HP_YAW)
    return c * x - s * y + HP_T[0], s * x + c * y + HP_T[1]


def make_hallpass(root):
    import json
    ring = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    F = lambda cls, typ, coords, **p: {"type": "Feature", "properties": {"class": cls, **p},
                                       "geometry": {"type": typ, "coordinates": coords}}

    def walls_rect(x0, y0, x1, y1, gap=None):               # double-line exterior walls, 0.2 m thick, optional south gap
        out = []
        for d in (0.0, 0.2):
            a0, b0, a1, b1 = x0 + d, y0 + d, x1 - d, y1 - d
            south = [[[a0, b0], [gap[0], b0]], [[gap[1], b0], [a1, b0]]] if gap else [[[a0, b0], [a1, b0]]]
            for seg in south + [[[a1, b0], [a1, b1]], [[a1, b1], [a0, b1]], [[a0, b1], [a0, b0]]]:
                out.append(F("wall", "LineString", seg, layer="WALL-FULL"))
        if gap:                                               # door jambs close the wall ends
            out += [F("wall", "LineString", [[gap[0], y0], [gap[0], y0 + 0.2]], layer="WALL-FULL"),
                    F("wall", "LineString", [[gap[1], y0], [gap[1], y0 + 0.2]], layer="WALL-FULL")]
        return out

    common = [F("room", "Polygon", [ring(14, 2, 17, 8)], kind="stair", number="ST1"),
              F("room", "Polygon", [ring(1, 8, 3.5, 11)], kind="elevator", number="EL1")]
    f1 = walls_rect(0, 0, 24, 12, gap=(5.0, 6.5)) + common + [
        F("floor_outline", "Polygon", [ring(0, 0, 24, 12)]),
        F("door_opening", "LineString", [[5.0, 0.1], [6.5, 0.1]], kind="single", width_m=1.5),
        F("door", "LineString", [[5.0, 0.1], [6.5, 0.1]], layer="DOOR"),           # leaf drawn closed: ignored
        F("furniture", "Polygon", [ring(8, 2, 9, 3)], height_m=0.75, size_class="table"),
        F("wall", "LineString", [[0, -3], [10, -3]], layer="WALL-FULL")]          # site wall outside the outline
    f2 = walls_rect(0, 0, 20, 12) + common + [
        F("floor_outline", "Polygon", [ring(0, 0, 20, 12)]),
        F("room", "Polygon", [ring(6, 4, 10, 8)], kind="void"),
        F("wall", "LineString", [[6, 4], [10, 8]], layer="WALL-FULL"),            # the X plans draw across a void
        F("wall", "LineString", [[6, 8], [10, 4]], layer="WALL-FULL")] + \
        [F("handrail", "LineString", s, layer="HANDRAIL") for s in
         ([[5.9, 3.9], [10.1, 3.9]], [[10.1, 3.9], [10.1, 8.1]], [[10.1, 8.1], [5.9, 8.1]], [[5.9, 8.1], [5.9, 3.9]])]
    for lv, feats in (("01", f1), ("02", f2)):
        p = root / "buildings" / "tb" / "floors"
        p.mkdir(parents=True, exist_ok=True)
        json.dump({"type": "FeatureCollection", "features": feats}, open(p / f"{lv}.geojson", "w"))
    json.dump({"site": {"origin_utm": list(HP_ORG)}, "buildings": {"tb": {
        "to_site": {"x": HP_T[0], "y": HP_T[1], "yaw_rad": HP_YAW}, "placement_rms_m": 0.1, "elevation_status": "drawing",
        "levels": {"01": {"elevation_m": 40.0}, "02": {"elevation_m": 44.0}}}}}, open(root / "frames.json", "w"))
    ex, ey = hp_site(2.25, 9.5)
    sx, sy = hp_site(15.5, 5.0)
    sd = {"lifts": [{"name": "tb_EL1", "x": ex, "y": ey, "yaw": HP_YAW, "width": 2.0, "depth": 2.4, "levels": ["tb/01", "tb/02"]}],
          "stairs3d": [{"building": "tb", "lower": "tb/01", "upper": "tb/02", "name": "ST1", "cx": sx, "cy": sy,
                        "yaw": HP_YAW + math.pi / 2, "L": 6.0, "W": 3.0, "z0": 40.0, "z1": 44.0, "risers": 22,
                        "riser_m": 4.0 / 22, "kind": "switchback"}]}
    (root / "campus").mkdir(exist_ok=True)
    (root / "campus" / "site_data.js").write_text("window.SITE_DATA=" + json.dumps(sd) + ";")


hp_root = tmp / "hallpass"
make_hallpass(hp_root)
hcfg = {**cfg, "root": str(tmp / "hp_tiles"), "priority": {"geometry": ["hp"], "semantics": ["hp"], "material": ["hp"]},
        "sources": [{"name": "hp", "type": "hallpass", "path": str(hp_root), "conf": 4.6, "z_std": 0.03, "furniture_conf": 1.4}]}
yaml.safe_dump(hcfg, open(tmp / "hp.yaml", "w"))
hp_logs = []
build(tmp / "hp.yaml", log=lambda s: (hp_logs.append(s), print("   ", s)))
_hp_cache = {}


def hp(x, y, z_ref, rule="mapper"):
    sx_, sy_ = hp_site(x, y)
    E, N = sx_ + HP_ORG[0], sy_ + HP_ORG[1]
    key = GRID.key(E, N)
    E0, N0 = GRID.origin(key)
    ck = (key, z_ref, rule)
    if ck not in _hp_cache:
        f = tmp / "hp_tiles" / "hp" / f"{key[0]}_{key[1]}.npz"
        _hp_cache[ck] = slice_tile(ColumnTile.load(f), z_ref, SliceParams(-2, 2, 0.5, 0.05, rule)) if f.exists() else None
    S = _hp_cache[ck]
    if S is None:
        return {"found": False, "label": 255, "elev": np.nan, "blocked": False, "conf": 0.0, "elev_std": np.nan}
    r, c = int((N - N0) // GRID.res), int((E - E0) // GRID.res)
    return {k: v[r, c] for k, v in S.items()}


Z1, Z2 = 40.42, 44.42
d = hp(4, 4, Z1)
check("hallpass: frames.json placement, L1 floor 40.00, z_std 0.05 (drawing)",
      d["found"] and abs(d["elev"] - 40.0) < 1e-3 and lab(d) == "floor" and abs(d["elev_std"] - 0.05) < 1e-3,
      f"{lab(d)} {d['elev']:.3f} std {d['elev_std']:.3f}")
d = hp(12, 0.1, Z1)
check("hallpass: between the two lines of a wall: wall, lethal", lethal(d), f"{lab(d)} elev {d['elev']:.2f}")
d = hp(5.75, 0.1, Z1)
check("hallpass: door opening (leaf drawn closed): door, free, 40.0",
      lab(d) == "door" and not lethal(d) and abs(d["elev"] - 40.0) < 0.03, f"{lab(d)} {d['elev']:.3f}")
d = hp(8.5, 2.5, Z1)
check("hallpass: table: furniture 40.75, lethal, conf 1.4", lab(d) == "furniture" and lethal(d) and
      abs(d["elev"] - 40.75) < 0.02 and abs(d["conf"] - 1.4) < 0.01, f"{lab(d)} {d['elev']:.2f} conf {d['conf']:.2f}")
d = hp(5, -3, Z1)
check("hallpass: wall outside the outline = site wall, top 41.0", lab(d) == "wall" and abs(d["elev"] - 41.0) < 0.03,
      f"{lab(d)} {d['elev']:.2f}")
# switchback ST1 along +y of the building: flight 1 on the stair's right (building x 15.55..17.0), treads every 0.3 m from
# y = 2.3; tread k top at 40 + (k+1) * 4/22
for k in (0, 4):
    d = hp(16.3, 2.3 + 0.3 * k + 0.15, Z1)
    want = 40.0 + (k + 1) * 4.0 / 22
    check(f"hallpass: stairs3d tread {k}: stairs at {want:.2f}, not lethal",
          lab(d) == "stairs" and abs(d["elev"] - want) < 0.03 and not lethal(d), f"{lab(d)} {d['elev']:.3f}")
d = hp(15.5, 2.1, Z1)
check("hallpass: stairwell floor landing at 40.0, stairs", lab(d) == "stairs" and abs(d["elev"] - 40.0) < 0.03,
      f"{lab(d)} {d['elev']:.3f}")
for z, zz in ((Z1, 40.0), (Z2, 44.0)):
    d = hp(2.25, 9.5, z)
    check(f"hallpass: lift serves both levels: elevator at {zz:.1f}", lab(d) == "elevator" and abs(d["elev"] - zz) < 0.03,
          f"{lab(d)} {d['elev']:.3f}")
d = hp(7.0, 6.0, Z2)
check("hallpass: L2 void (and the X drawn across it): no prior", not d["found"], f"{lab(d)} {d['elev']:.2f}")
d = hp(8.0, 3.9, Z2)
check("hallpass: L2 handrail round the void: lethal", lethal(d), f"{lab(d)} {d['elev']:.2f}")
d = hp(22, 6, Z2)
check("hallpass: roof over L1 where L2 does not reach: 44.0, unlabelled", d["found"] and abs(d["elev"] - 44.0) < 0.03
      and d["label"] == 255, f"{lab(d) if d['label'] != 255 else 'none'} {d['elev']:.2f}")
d = hp(12, 0.1, Z1, "clearance")
check("hallpass: L1 wall under the L2 slab keeps its label (clearance rule)", lab(d) == "wall" and d["blocked"],
      f"{lab(d)} blocked {d['blocked']}")

# ---------------------------------------------------------------- airborne lidar points (fetch_3dep.py format)
rng = np.random.default_rng(0)
LAT0, LON0 = 47.6534, -122.3066


def pts_box(x0, y0, x1, y1, z, nret, cls, dens=16):
    k = int((x1 - x0) * (y1 - y0) * dens)
    return np.column_stack([rng.uniform(x0, x1, k), rng.uniform(y0, y1, k), np.broadcast_to(z, (k,)) if np.isscalar(z)
                            else rng.uniform(z[0], z[1], k), np.full(k, nret), np.full(k, cls)])


Z0 = 40.0
parts = [pts_box(-40, -40, 40, 40, Z0, 1, 2, 3),                          # ground returns
         pts_box(0, 0, 10, 8, Z0 + 12, 1, 1),                              # flat roof, single returns
         pts_box(-20, 5, -14, 11, (Z0 + 5, Z0 + 9), 3, 1, 30),             # canopy, multi-return
         pts_box(-17.25, 7.75, -16.75, 8.25, (Z0 + 0.5, Z0 + 2.0), 1, 1, 200),   # trunk under it
         pts_box(-20, -10, -10, -9.6, (Z0 + 0.4, Z0 + 1.0), 1, 1, 60),     # low wall
         pts_box(10, -20, 14, -16, (Z0 + 0.4, Z0 + 1.2), 3, 1, 40)]        # shrub, multi-return
Pp = np.concatenate(parts)
np.savez_compressed(tmp / "als.npz", lat0=LAT0, lon0=LON0, dataset="synthetic", x_e=Pp[:, 0], y_e=Pp[:, 1], z=Pp[:, 2],
                    number_of_returns=Pp[:, 3].astype(np.uint8), return_number=np.ones(len(Pp), np.uint8),
                    classification=Pp[:, 4].astype(np.uint8), intensity=np.zeros(len(Pp), np.uint16))
from pyproj import Transformer  # noqa: E402
_t = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
_cx, _cy = _t.transform(LON0, LAT0)
_kk = 1 / math.cos(math.radians(LAT0))
_to = Transformer.from_crs("EPSG:3857", "EPSG:32610", always_xy=True)
acfg = {**cfg, "root": str(tmp / "als_tiles"), "priority": {"geometry": ["als"], "semantics": ["als"], "material": ["als"]},
        "sources": [{"name": "als", "type": "points", "path": str(tmp / "als.npz"),
                     "conf": {"default": 2.0, "building": 2.3, "overhead": 1.5}, "z_std": {"default": 0.3, "ground": 0.1}}]}
yaml.safe_dump(acfg, open(tmp / "als.yaml", "w"))
build(tmp / "als.yaml", log=lambda s: print("   ", s))


def als_at(x, y, rule="mapper"):
    E, N = _to.transform(_cx + x * _kk, _cy + y * _kk)
    key = GRID.key(E, N)
    E0, N0 = GRID.origin(key)
    S = slice_tile(ColumnTile.load(tmp / "als_tiles" / "als" / f"{key[0]}_{key[1]}.npz"), Z0 + 0.42,
                   SliceParams(-2, 2, 0.5, 0.05, rule))
    r, c = int((N - N0) // GRID.res), int((E - E0) // GRID.res)
    return {k: v[r, c] for k, v in S.items()}


d = als_at(30, 30)
check("als: open ground from class 2 returns: 40.00", lab(d) == "ground" and abs(d["elev"] - Z0) < 0.02, f"{lab(d)} {d['elev']:.3f}")
d = als_at(5, 4)
check("als: flat single-return roof -> building, lethal", lab(d) == "building" and lethal(d), f"{lab(d)} blocked {d['blocked']}")
d = als_at(-19, 6)
check("als: under the canopy (5-9 m up): ground, free", lab(d) == "ground" and not lethal(d) and abs(d["elev"] - Z0) < 0.05,
      f"{lab(d)} {d['elev']:.2f}")
d = als_at(-17.0, 8.0)
check("als: trunk the scan hit under the canopy: vegetation, lethal", lab(d) == "vegetation" and lethal(d), f"{lab(d)} {d['elev']:.2f}")
d = als_at(-15, -9.8)
check("als: low wall (single returns): rigid, lethal", lab(d) == "rigid" and lethal(d), f"{lab(d)} {d['elev']:.2f}")
d = als_at(12, -18)
check("als: shrub (multi-return): vegetation, lethal", lab(d) == "vegetation" and lethal(d), f"{lab(d)} {d['elev']:.2f}")

# ---------------------------------------------------------------- streaming: 3x3 + hysteresis
sroot = tmp / "tiles_stream"
(sroot / "s").mkdir(parents=True, exist_ok=True)
base = GRID.key(552000.0, 5277600.0)
for dj in range(-2, 4):
    for di in range(-2, 4):
        key = (base[0] + di, base[1] + dj)
        from_runs(key, n, "s", [0], 0.0, 0.1, 0.1, 0, 0.0, -1).save(sroot / "s" / f"{key[0]}_{key[1]}.npz")
yaml.safe_dump({"grid": cfg["grid"], "slice": cfg["slice"], "priority": {"geometry": ["s"]}, "sources": ["s"],
                "loader": {"hysteresis": 0.25}}, open(sroot / "tileset.yaml", "w"))
import shutil  # noqa: E402
shutil.copy(CLASSES_DEFAULT, sroot / "prior_classes.yaml")
L = TileLoader(sroot)
T = GRID.tile_m
E0, N0 = GRID.origin(base)
ok_cover, ok_bound, max_loaded = True, True, 0
for x in np.linspace(0.5 * T, 2.5 * T, 81):                    # drive east across two tile borders
    keys = {k for _, k in L.update(E0 + x, N0 + 0.5 * T, wait=True)}
    want = set(GRID.neighbours(GRID.key(E0 + x, N0 + 0.5 * T)))
    ok_cover &= want <= keys
    ok_bound &= all(GRID.chebyshev_to_tile(E0 + x, N0 + 0.5 * T, k) <= T * 1.25 + 1e-9 for k in keys)
    max_loaded = max(max_loaded, len(keys))
check("stream: 3x3 around the robot always loaded", ok_cover)
check("stream: nothing kept beyond 1.25 tiles", ok_bound, f"max tiles held {max_loaded}")
n_ev = len(L.log)
xb = E0 + 2 * T                                                # border between tiles base+1 and base+2
for x in [xb - 0.1 * T, xb + 0.1 * T] * 10:                     # dither across the border
    L.update(x, N0 + 0.5 * T, wait=True)
check("stream: dithering +-0.1 tile across a border: no reloads", len(L.log) - n_ev <= 3,
      f"{len(L.log) - n_ev} load/drop events (3 = the first crossing)")
L.close()

print(f"\n{len(fails)} failed" + (f": {fails}" if fails else ""), f"(files in {tmp})" if args.keep else "")
if _td:
    _td.cleanup()
sys.exit(1 if fails else 0)
