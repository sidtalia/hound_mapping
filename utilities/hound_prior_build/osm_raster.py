"""OSM ways -> rule-id raster on a UTM grid, with the rule table of utilities/configs/osm_concepts.yaml (OSM categories translated
into the canonical concepts of hound_prior/prior_classes.yaml).

rasterize(osm_json, rules_yaml, classes_yaml, E0, N0, res, W, H) -> (ids uint8 [H, W], signs int8 [n_rules + 1, K], names)
  ids: row = north from N0 (row 0 = southmost), col = east from E0; 0 = no rule, r = rules[r - 1].
  signs[r, k]: +1 the rule is evidence for concept k, -1 rules it out, 0 says nothing (signs[0] = 0).
"""
import json

import numpy as np
import yaml

from . import require


def _expand(names, concepts, groups, where):
    out = []
    for n in names or []:
        if n in groups:
            out += _expand(groups[n], concepts, groups, where)
        elif n in concepts:
            out.append(n)
        else:
            raise ValueError(f"{where}: unknown concept or group {n!r}")
    return out


def _matches(cond, tags):
    for k, vals in cond.items():
        v = tags.get(k)
        ok = any((x == "~" and v is None) or (x == "*" and v is not None) or (v is not None and str(v) == str(x))
                 for x in vals)
        if not ok:
            return False
    return True


def _width(tags, rule):
    w = rule.get("width", 2.0)
    if isinstance(w, dict):
        w = w.get(tags.get("highway"), 3.0)
    try:
        return float(str(tags.get("width", "")).split()[0])
    except (ValueError, IndexError):
        return float(w)


def load_rules(rules_yaml, classes_yaml):
    R = yaml.safe_load(open(rules_yaml))
    C = yaml.safe_load(open(classes_yaml))
    concepts, groups = list(C["concepts"]), C.get("groups", {})
    rules = R["rules"]
    signs = np.zeros((len(rules) + 1, len(concepts)), np.int8)
    for i, r in enumerate(rules):
        for n in _expand(r.get("not_bits"), concepts, groups, f"rule {r['name']}"):
            signs[i + 1, concepts.index(n)] = -1
        for n in _expand(r.get("bits"), concepts, groups, f"rule {r['name']}"):
            signs[i + 1, concepts.index(n)] = 1
    return R, rules, signs


def rasterize(osm_json, rules_yaml, classes_yaml, E0, N0, res, W, H, log=print):
    R, rules, signs = load_rules(rules_yaml, classes_yaml)
    skip = R.get("skip", {})
    Image, ImageDraw = require("PIL.Image", "osm"), require("PIL.ImageDraw", "osm")
    tr = require("pyproj", "geo").Transformer.from_crs(4326, R.get("epsg", 32610), always_xy=True)
    N1 = N0 + H * res

    def px(geom):
        e, n = tr.transform(np.array([g["lon"] for g in geom]), np.array([g["lat"] for g in geom]))
        return list(zip((e - E0) / res, (N1 - n) / res))  # image row 0 = north; flipped at the end

    items = []  # (z, rule index, kind, width_px, points)
    counts = np.zeros(len(rules), int)
    for el in json.load(open(osm_json))["elements"]:
        t = el.get("tags", {})
        if any(_matches({k: v}, t) for k, v in skip.items()):
            continue
        ri = next((i for i, r in enumerate(rules) if _matches(r["match"], t)), None)
        if ri is None:
            continue
        r = rules[ri]
        if el["type"] == "way" and "geometry" in el:
            rings = [el["geometry"]]
        else:
            rings = [m["geometry"] for m in el.get("members", []) if m.get("role") == "outer" and "geometry" in m]
        for g in rings:
            closed = len(g) > 3 and g[0]["lat"] == g[-1]["lat"] and g[0]["lon"] == g[-1]["lon"]
            if r["geom"] == "area" and not (closed or el["type"] == "relation"):
                continue
            items.append((r.get("z", 0), ri, r["geom"], max(1, int(round(_width(t, r) / res))), px(g)))
            counts[ri] += 1
    img = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(img)
    for z, ri, kind, wp, p in sorted(items, key=lambda it: it[0]):
        if kind == "area":
            if len(p) > 2:
                dr.polygon(p, fill=ri + 1)
        else:
            dr.line(p, fill=ri + 1, width=wp, joint="curve")
            rr = wp / 2
            for x, y in (p[0], p[-1]):
                dr.ellipse([x - rr, y - rr, x + rr, y + rr], fill=ri + 1)
    ids = np.array(img)[::-1].copy()  # row 0 = south
    log("osm rules: " + ", ".join(f"{r['name']} {c}" for r, c in zip(rules, counts) if c))
    return ids, signs, [r["name"] for r in rules]
