"""IFC (IFC2x3 / IFC4; Revit exports IFC) -> column runs.

Placement: IfcMapConversion + IfcProjectedCRS when the file has them (IFC4 georeferencing), else the source's
`georef: {E0, N0, z0, yaw_deg, scale}` (yaw: model +x towards this angle from east, CCW). `georef` given in the config
always overrides the file. Heights: z_abs = OrthogonalHeight (or z0) + model z.
Classes: by entity (and PredefinedType) through `ifc_class_map` (defaults below; first match wins, keys
"IfcSlab.ROOF" before "IfcSlab"). Entities not in the map are `rigid` (the safe default), except IfcSpace,
IfcOpeningElement, IfcAnnotation, IfcGrid, IfcVirtualElement, IfcSite, which are skipped.
Marks instead of solids:
  door      the leaf is drawn closed, so its geometry is not used; its footprint gets a thin `door` interval at its
            lowest point (it merges into the slab top and keeps the door label by rank).
  elevator  IfcTransportElement (ELEVATOR) and shaft spaces named like `elevator_name_regex`: footprint gets a thin
            `elevator` interval at its lowest point and at every storey elevation (the car floor at each landing;
            assumes the elevator serves all storeys).
"""
import re

import numpy as np

from ..geometry import cat_runs, raster_cells, triangles_to_runs
from .. import require

DEFAULT_MAP = {
    "IfcSlab.ROOF": "building", "IfcSlab": "floor", "IfcCovering.FLOORING": "floor", "IfcCovering.CEILING": "ceiling",
    "IfcCovering": "floor", "IfcRoof": "building",
    "IfcWall": "wall", "IfcWallStandardCase": "wall", "IfcCurtainWall": "wall", "IfcWindow": "wall", "IfcPlate": "wall",
    "IfcMember": "rigid", "IfcColumn": "rigid", "IfcBeam": "rigid", "IfcRailing": "rigid", "IfcFooting": "floor",
    "IfcStair": "stairs", "IfcStairFlight": "stairs", "IfcRamp": "ramp", "IfcRampFlight": "ramp",
    "IfcFurnishingElement": "furniture", "IfcFurniture": "furniture", "IfcBuildingElementProxy": "rigid",
    "IfcDoor": "door", "IfcTransportElement": "elevator",
}
SKIP = ("IfcSpace", "IfcOpeningElement", "IfcAnnotation", "IfcGrid", "IfcVirtualElement", "IfcSite")
MARKS = ("door", "elevator")


def _georef(f, cfg, grid):
    """Returns fn(xyz_model_m) -> (E, N, z_abs) in the grid's EPSG, and a description."""
    require("ifcopenshell", "ifc")
    import ifcopenshell.util.unit
    unit = ifcopenshell.util.unit.calculate_unit_scale(f)    # project length unit -> m
    g = cfg.get("georef")
    mc = []
    if g is None:
        try:
            mc = f.by_type("IfcMapConversion")
        except RuntimeError:                                  # IFC2x3 has no such entity
            mc = []
    if g is not None or not mc:
        g = g or {"E0": 0.0, "N0": 0.0, "z0": 0.0, "yaw_deg": 0.0, "scale": 1.0}
        th, sc = np.radians(g.get("yaw_deg", 0.0)), g.get("scale", 1.0)
        c, s = np.cos(th) * sc, np.sin(th) * sc
        E0, N0, z0 = g["E0"], g["N0"], g.get("z0", 0.0)
        desc = {"from": "config", **g}
        epsg_src = grid.epsg
    else:
        m = mc[0]
        sc = (m.Scale or 1.0) / unit                         # model metres -> project units -> map units
        a, o = (m.XAxisAbscissa or 1.0), (m.XAxisOrdinate or 0.0)
        r = np.hypot(a, o)
        c, s = a / r * sc, o / r * sc
        E0, N0, z0 = float(m.Eastings), float(m.Northings), float(m.OrthogonalHeight or 0.0)
        name = getattr(m.TargetCRS, "Name", "") or ""
        mm = re.search(r"(\d{4,5})", name)
        epsg_src = int(mm.group(1)) if mm else grid.epsg
        desc = {"from": "IfcMapConversion", "E0": E0, "N0": N0, "z0": z0, "yaw_deg": float(np.degrees(np.arctan2(o, a))),
                "scale": float(sc), "crs": name}
    tf = None
    if epsg_src != grid.epsg:
        require("pyproj", "geo")
        from pyproj import Transformer
        tf = Transformer.from_crs(f"EPSG:{epsg_src}", f"EPSG:{grid.epsg}", always_xy=True)

    def apply(P):
        E = E0 + c * P[:, 0] - s * P[:, 1]
        N = N0 + s * P[:, 0] + c * P[:, 1]
        if tf is not None:
            E, N = tf.transform(E, N)
        return np.column_stack([E, N, z0 + P[:, 2]])

    return apply, desc


def _cls(entity, cmap):
    t = entity.is_a()
    pt = getattr(entity, "PredefinedType", None)
    for key in ([f"{t}.{pt}"] if pt else []) + [t]:
        if key in cmap:
            return cmap[key]
    for key, v in cmap.items():                              # supertypes (e.g. IfcWallElementedCase -> IfcWall)
        if "." not in key and entity.is_a(key):
            return v
    return "rigid"


def ifc_runs(cfg, grid, classes, log=print):
    require("ifcopenshell", "ifc")
    import ifcopenshell
    import ifcopenshell.geom
    import ifcopenshell.util.placement
    import ifcopenshell.util.unit
    f = ifcopenshell.open(cfg["path"])
    unit = ifcopenshell.util.unit.calculate_unit_scale(f)
    cmap = {**DEFAULT_MAP, **cfg.get("ifc_class_map", {})}
    elev_re = re.compile(cfg.get("elevator_name_regex", r"(?i)elev|lift|aufzug"))
    to_world, gdesc = _georef(f, cfg, grid)
    st = ifcopenshell.geom.settings()
    st.set("use-world-coords", True)
    V, F, lab, mat, elem, marks = [], [], [], [], [], []
    nv, counts = 0, {}
    it = ifcopenshell.geom.iterator(st, f, int(cfg.get("threads", 4)))
    if it.initialize():
        while True:
            sh = it.get()
            e = f.by_id(sh.id)
            is_shaft = e.is_a("IfcSpace") and bool(elev_re.search(f"{e.Name} {getattr(e, 'LongName', '')}"))
            if e.is_a() not in SKIP or is_shaft:
                name = "elevator" if is_shaft else _cls(e, cmap)
                if e.is_a("IfcTransportElement") and getattr(e, "PredefinedType", None) not in (None, "ELEVATOR", "NOTDEFINED"):
                    name = "rigid"                            # escalators, conveyors
                v = np.asarray(sh.geometry.verts, np.float64).reshape(-1, 3)
                fc = np.asarray(sh.geometry.faces, np.int64).reshape(-1, 3)
                if len(fc):
                    vw = to_world(v)
                    counts[name] = counts.get(name, 0) + 1
                    if name in MARKS:
                        marks.append((name, vw, fc))
                    else:
                        cid = classes.id(name)
                        V.append(vw)
                        F.append(fc + nv)
                        nv += len(v)
                        lab.append(np.full(len(fc), cid, np.int16))
                        mat.append(np.full(len(fc), classes.material(name), np.int16))
                        elem.append(np.full(len(fc), sh.id, np.int64))
            if not it.next():
                break
    storeys = []
    for s in f.by_type("IfcBuildingStorey"):
        M = ifcopenshell.util.placement.get_local_placement(s.ObjectPlacement) if s.ObjectPlacement else np.eye(4)
        z = to_world(np.array([[0.0, 0.0, M[2, 3] * unit]]))[0, 2]
        storeys.append((s.Name, float(z)))
    storeys.sort(key=lambda t: t[1])
    log(f"  ifc: {sum(counts.values())} elements {counts}; storeys {[(n, round(z, 2)) for n, z in storeys]}; georef {gdesc['from']}")
    runs = []
    if V:
        V, F = np.concatenate(V), np.concatenate(F)
        runs.append(triangles_to_runs(V, F, np.concatenate(lab), np.concatenate(mat), np.concatenate(elem),
                                      grid.res, cfg.get("step", grid.res)))
    runs.append(_mark_runs(marks, storeys, grid, classes))
    meta = {"georef": gdesc, "storeys": storeys, "element_counts": counts}
    return cat_runs(runs), meta


def _mark_runs(marks, storeys, grid, classes, thick=0.02):
    out = []
    for name, vw, fc in marks:
        tri = vw[fc]
        cells = [np.stack([gx, gy], 1) for _, gx, gy, _ in raster_cells(tri[:, :, :2], grid.res)]
        if not cells:
            continue
        cells = np.unique(np.concatenate(cells), axis=0)
        zb = float(vw[:, 2].min())
        zs = [zb] if name == "door" else sorted({round(zb, 3)} | {round(z, 3) for _, z in storeys})
        cid = classes.id(name)
        for z in zs:
            out.append({"gx": cells[:, 0], "gy": cells[:, 1], "z_lo": np.full(len(cells), z - thick),
                        "z_hi": np.full(len(cells), z), "label": np.full(len(cells), cid, np.int16),
                        "material": np.full(len(cells), classes.material(name), np.int16)})
    return cat_runs(out)
