"""DXF floor plan (one storey per file) -> column runs.

A plan has no heights, so the config gives them: floor_z (absolute, same datum as the other sources), height (floor to
ceiling, the wall height), slab (thickness). Placement: `georef: {E0, N0, yaw_deg, scale}` applied after the drawing
units ($INSUNITS, or `units_m` to override) are turned into metres.
Layers -> classes by regex, first match wins (`layer_map`, defaults: AIA CAD layer names). Unmatched layers are
ignored and listed in the log, because plans carry many annotation layers.
  wall, rigid       linework rasterised at res, closed outlines filled; solid from slab bottom to floor_z + height
  furniture         same, up to floor_z + furniture_h
  stairs, elevator, door   thin intervals at floor_z (labels on the floor; a plan has no tread heights, so stairs
                    get z_std = stairs_z_std)
Wall linework is closed by `wall_fill_m` (0.4 m: fills between the two lines of a wall). Building footprint (where
the slab is): closed outlines on `outline_layer` if given, else the walls dilated by `outline_close_m` (bridges door
gaps), holes filled, eroded back. The erosion leaves the outer ~0.1 m of a door gap outside the footprint, where
the outdoor sources take over; the gap is never blocked.
"""
import re

import numpy as np
from scipy import ndimage

from ..geometry import cat_runs, disk, raster_paths
from .. import require

DEFAULT_LAYERS = [
    [r"(?i)^A-DOOR|DOOR", "door"],
    [r"(?i)^A-FLOR-STRS|^A-STRS|STAIR", "stairs"],
    [r"(?i)^A-FLOR-EVTR|^A-EVTR|ELEV|LIFT", "elevator"],
    [r"(?i)^A-WALL|^A-GLAZ|WALL|GLAZ", "wall"],
    [r"(?i)^[AS]-COLS|COLUMN|^A-FLOR-HRAL|RAIL", "rigid"],
    [r"(?i)^[AI]-FURN|FURN", "furniture"],
]
UNITS = {1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}
FILLED = ("wall", "rigid", "furniture", "stairs", "elevator")


def _primitives(entities, layer_of_parent=None, depth=0):
    for e in entities:
        if e.dxftype() == "INSERT" and depth < 8:
            parent = e.dxf.layer
            try:
                ves = list(e.virtual_entities())
            except Exception:
                continue
            for ve in ves:
                if ve.dxf.layer == "0":
                    ve.dxf.layer = parent
            yield from _primitives(ves, parent, depth + 1)
        else:
            yield e


def _paths(e, tol):
    require("ezdxf", "dxf")
    import ezdxf.path as ep
    t = e.dxftype()
    try:
        if t == "HATCH":
            ps = list(ep.from_hatch(e))
        elif t in ("LINE", "ARC", "CIRCLE", "ELLIPSE", "SPLINE", "LWPOLYLINE", "POLYLINE", "SOLID", "TRACE", "3DFACE"):
            ps = [ep.make_path(e)]
        else:
            return []
    except Exception:
        return []
    out = []
    for p in ps:
        pts = np.array([(v.x, v.y) for v in p.flattening(tol)], float)
        if len(pts) >= 2:
            closed = p.is_closed or t in ("CIRCLE", "HATCH", "SOLID", "TRACE", "3DFACE") or \
                (t == "LWPOLYLINE" and e.closed) or (t == "POLYLINE" and e.is_closed)
            out.append((pts, bool(closed)))
    return out


def dxf_runs(cfg, grid, classes, log=print):
    require("ezdxf", "dxf")
    import ezdxf
    doc = ezdxf.readfile(cfg["path"])
    units = cfg.get("units_m") or UNITS.get(int(doc.header.get("$INSUNITS", 0)), 1.0)
    g = cfg.get("georef", {})
    th, sc = np.radians(g.get("yaw_deg", 0.0)), g.get("scale", 1.0) * units
    c, s = np.cos(th) * sc, np.sin(th) * sc
    to_world = lambda P: np.column_stack([g.get("E0", 0.0) + c * P[:, 0] - s * P[:, 1], g.get("N0", 0.0) + s * P[:, 0] + c * P[:, 1]])
    lmap = [(re.compile(r), k) for r, k in cfg.get("layer_map", DEFAULT_LAYERS)]
    out_re = re.compile(cfg["outline_layer"]) if cfg.get("outline_layer") else None
    tol = cfg.get("flatten_m", 0.01) / units
    shapes = {}                                          # class -> list of (world xy, closed)
    unmatched, matched = {}, {}
    for e in _primitives(doc.modelspace()):
        layer = e.dxf.layer
        cls = "outline" if out_re and out_re.search(layer) else next((k for r, k in lmap if r.search(layer)), None)
        if cls is None:
            unmatched[layer] = unmatched.get(layer, 0) + 1
            continue
        for pts, closed in _paths(e, tol):
            shapes.setdefault(cls, []).append((to_world(pts), closed))
            matched[cls] = matched.get(cls, 0) + 1
    log(f"  dxf: units {units} m; paths per class {matched}; ignored layers {dict(sorted(unmatched.items()))}")
    allp = np.concatenate([p for v in shapes.values() for p, _ in v]) if shapes else np.zeros((0, 2))
    if len(allp) == 0:
        return cat_runs([]), {"units_m": units}
    res = grid.res
    pad = int(np.ceil(cfg.get("outline_close_m", 1.0) / res)) + 4
    g0 = np.floor(allp.min(0) / res).astype(np.int64) - pad
    g1 = np.floor(allp.max(0) / res).astype(np.int64) + pad
    W, H = g1 - g0 + 1

    R = {k: raster_paths(v, g0, W, H, res, k in FILLED or k == "outline") for k, v in shapes.items()}

    rw = int(np.ceil(cfg.get("wall_fill_m", 0.4) / 2 / res))          # fill between the two lines of a wall
    if "wall" in R and rw > 0:
        R["wall"] = ndimage.binary_closing(R["wall"], disk(rw), border_value=0) | R["wall"]
    if "outline" in R:
        foot = ndimage.binary_fill_holes(R["outline"])
    else:
        # dilate (bridges door gaps), fill the rooms, erode back; a plain closing does not bridge gaps in thin lines
        solid = R.get("wall", np.zeros((H, W), bool)) | R.get("rigid", np.zeros((H, W), bool))
        r = int(round(cfg.get("outline_close_m", 1.0) / res))
        foot = ndimage.binary_erosion(ndimage.binary_fill_holes(ndimage.binary_dilation(solid, disk(r))), disk(r),
                                      border_value=0) | solid
    fz, hgt, slab = float(cfg["floor_z"]), float(cfg.get("height", 3.0)), float(cfg.get("slab", 0.3))
    out = []

    def emit(mask, z_lo, z_hi, name):
        iy, ix = np.nonzero(mask)
        if len(ix):
            out.append({"gx": ix + g0[0], "gy": iy + g0[1], "z_lo": np.full(len(ix), z_lo), "z_hi": np.full(len(ix), z_hi),
                        "label": np.full(len(ix), classes.id(name), np.int16),
                        "material": np.full(len(ix), classes.material(name), np.int16)})

    emit(foot, fz - slab, fz, "floor")
    for k in ("wall", "rigid"):
        if k in R:
            emit(R[k], fz - slab, fz + hgt, k)
    if "furniture" in R:
        emit(R["furniture"], fz, fz + cfg.get("furniture_h", 0.8), "furniture")
    for k in ("stairs", "elevator", "door"):
        if k in R:
            emit(R[k] & foot if k != "door" else R[k], fz - 0.02, fz, k)
    meta = {"units_m": units, "floor_z": fz, "height": hgt, "footprint_m2": float(foot.sum() * res * res),
            "ignored_layers": unmatched}
    return cat_runs(out), meta
