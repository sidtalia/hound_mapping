"""Column store: the prior as solid height ranges per 5 cm cell, in the form the mapper's BEV kernel reads (option 3,
Sid 2026-12-22). One region grid (whole tiles), CSR over cells, row = north, col = east.

Per range (12 B on disk and on the GPU):
  z_lo, z_hi  float32, absolute metres (tile set datum)
  pal         uint16, row of the palette
  z_std_cm    uint8, height std of the range top in cm (255 = >= 2.55 m)
  src         uint8, index into `sources` (which source gave this column)
Palette row: int8[K] log-odds per concept (K = 64, concepts of the class table in bit order), in the live mask layer's
units (32 per nat), capped so live evidence always wins; fusion with live = sum. Plus class_set (uint32, every class
merged into the range), lethal (uint8: any of them lethal), material (int8, OSM material used, -1 none).
The planner-side readout (floor range -> terrain bits, ranges between floor and floor + robot height -> obstacle bits)
happens in the kernel; the store keeps every range with its own bits, so nothing is squashed here.

Column choice: per cell, the first source in `priority` with ranges there. Sources other than `unclipped` lose the
ranges that start above ground_ref + clip_m (tree crowns, upper ALS layers); ranges are never truncated.
Semantics per range: every member class votes (+conf on its bits, -conf on its not_bits; + wins over - if members
disagree); where no member says anything about a concept, the OSM material of `material_source` votes, if that
source's top in the cell is within semantic_z_tol of the range top (same rule as compose.py).
"""
import json
from pathlib import Path

import numpy as np
import yaml

from hound_prior.classes import LOGODDS_SCALE, Classes, resolve
from hound_prior.columns import ColumnTile

FIELDS = {"start": np.uint32, "z_lo": np.float32, "z_hi": np.float32, "pal": np.uint16, "z_std_cm": np.uint8,
          "src": np.uint8}


def load_classes(path=None):
    """hound_prior.classes.Classes (None / "default": hound_prior/prior_classes.yaml)."""
    return Classes(path)


def tile_ranges(root, sources, key, n, unclipped, clip_m, material_source, semantic_z_tol, mat_conf, osm_tile=None):
    per = {}
    for s in sources:
        p = Path(root) / s / f"{key[0]}_{key[1]}.npz"
        per[s] = ColumnTile.load(p) if p.exists() else None
    best = np.full(n * n, 255, np.uint8)
    for si, s in enumerate(sources):
        t = per[s]
        if t is not None:
            best[(best == 255) & (t.counts > 0)] = si
    parts = []
    for si, s in enumerate(sources):
        t = per[s]
        if t is None:
            continue
        cells = np.repeat(np.arange(n * n), t.counts)
        w = best[cells] == si
        parts.append(dict(cell=cells[w], z_lo=t.z_lo[w].astype(np.float32), z_hi=t.z_hi[w].astype(np.float32),
                          z_std=t.z_std[w], label=t.label[w], label_set=t.label_set[w], conf=t.conf[w],
                          src=np.full(w.sum(), si, np.uint8)))
    if not parts:
        return None
    R = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # drop non-CAD ranges that start above ground_ref + clip_m
    gref = np.full(n * n, np.inf, np.float32)
    np.minimum.at(gref, R["cell"], R["z_lo"])
    clip = ~np.isin(R["src"], [sources.index(s) for s in unclipped if s in sources])
    keep = ~clip | (R["z_lo"] <= gref[R["cell"]] + clip_m)
    R = {k: v[keep] for k, v in R.items()}
    # OSM material of the cell, if its top is near this range's top
    mat = np.full(len(R["cell"]), -1, np.int8)
    t = per.get(material_source)
    if t is not None:
        c = t.counts > 0
        top_i = t.start[:-1][c]                               # top-first: first range of each cell
        top_z = np.full(n * n, np.nan, np.float32)
        top_m = np.full(n * n, -1, np.int8)
        top_z[c], top_m[c] = t.z_hi[top_i], t.material[top_i]
        near = np.abs(top_z[R["cell"]] - R["z_hi"]) <= semantic_z_tol
        mat = np.where(near, top_m[R["cell"]], -1).astype(np.int8)
    R["material"] = mat
    # OSM rule of the cell on its ground range (the bottom range; CAD columns get none)
    osm = np.zeros(len(R["cell"]), np.uint8)
    if osm_tile is not None:
        bottom = np.full(n * n, np.inf, np.float32)
        np.minimum.at(bottom, R["cell"], R["z_lo"])
        ground = (R["z_lo"] == bottom[R["cell"]]) & ~np.isin(R["src"], [sources.index(s) for s in unclipped if s in sources])
        osm[ground] = osm_tile.ravel()[R["cell"][ground]]
    R["osm"] = osm
    # top first within each cell
    o = np.lexsort((-R["z_hi"], R["cell"]))
    return {k: v[o] for k, v in R.items()}


def palette_row(classes, label_set, conf, material, mat_conf, osm_sign=None, osm_conf=0.0):
    K = len(classes.concepts)
    members = [l for l in range(32) if (int(label_set) >> l) & 1]
    pos = np.zeros(K, bool)
    neg = np.zeros(K, bool)
    lethal = False
    for l in members:
        s = classes.bit_sign[l]
        pos |= s > 0
        neg |= s < 0
        lethal |= bool(classes.lethal[l])
    lo = np.where(pos, conf, np.where(neg, -conf, 0.0)) if conf > 0 else np.zeros(K)
    if osm_sign is not None and osm_conf > 0:                  # OSM rule (translated to concepts) before the material
        lo = np.where(lo != 0, lo, osm_conf * osm_sign)
    if material >= 0 and mat_conf > 0:
        lo = np.where(lo != 0, lo, mat_conf * classes.material_sign[material])
    q = np.clip(np.rint(lo * LOGODDS_SCALE), classes.prior_lo, classes.prior_hi).astype(np.int8)
    return q, lethal


def build_store(root, tiles, out, classes_path, sources=("hallpass", "als", "campus", "dep3"), unclipped=("hallpass",),
                clip_m=4.0, material_source="campus", semantic_z_tol=0.3, mat_conf=2.3, osm=None, osm_rules=None,
                log=print):
    """osm: Overpass JSON ('out body geom'); osm_rules: utilities/configs/osm_concepts.yaml (OSM -> canonical concepts). The rule of
    a cell votes on the cell's ground range before the material does (see osm_raster.py)."""
    root, out = Path(root), Path(out)
    ts = yaml.safe_load(open(root / "tileset.yaml"))
    n = int(round(ts["grid"]["tile_m"] / ts["grid"]["res"]))
    classes = load_classes(classes_path)
    sources = list(sources)
    i0, i1, j0, j1 = tiles                                    # inclusive tile key ranges
    NI, NJ = i1 - i0 + 1, j1 - j0 + 1
    W, H = NI * n, NJ * n
    osm_ids, osm_signs, osm_names, osm_conf = None, None, [], 0.0
    if osm:
        from .osm_raster import rasterize
        osm_ids, osm_signs, osm_names = rasterize(osm, osm_rules, resolve(classes_path), i0 * ts["grid"]["tile_m"],
                                                  j0 * ts["grid"]["tile_m"], ts["grid"]["res"], W, H, log=log)
        osm_conf = float(yaml.safe_load(open(osm_rules)).get("conf", 2.3))
    counts = np.zeros(W * H, np.int64)
    chunks = []
    pal_key = {}
    pal_rows, pal_meta = [], []
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            ot = None if osm_ids is None else osm_ids[(j - j0) * n:(j - j0 + 1) * n, (i - i0) * n:(i - i0 + 1) * n]
            R = tile_ranges(root, sources, (i, j), n, unclipped, clip_m, material_source, semantic_z_tol, mat_conf, ot)
            if R is None:
                continue
            r, c = R["cell"] // n, R["cell"] % n
            g = (r + (j - j0) * n) * W + (c + (i - i0) * n)
            np.add.at(counts, g, 1)
            cq = np.rint(R["conf"] * 10).astype(np.int32)      # palette key: conf at 0.1 nat
            keys = np.stack([R["label_set"].astype(np.int64), cq, R["material"].astype(np.int64),
                             R["osm"].astype(np.int64)], 1)
            uk, inv = np.unique(keys, axis=0, return_inverse=True)
            ids = np.empty(len(uk), np.uint16)
            for u, k in enumerate(map(tuple, uk)):
                if k not in pal_key:
                    row, leth = palette_row(classes, k[0], k[1] / 10.0, k[2], mat_conf,
                                            osm_signs[k[3]] if osm_signs is not None else None, osm_conf)
                    pal_key[k] = len(pal_rows)
                    pal_rows.append(row)
                    pal_meta.append((k[0], leth, k[2], k[3]))
                    if len(pal_rows) >= 65535:
                        raise RuntimeError("palette overflow")
                ids[u] = pal_key[k]
            zs = np.clip(np.rint(np.nan_to_num(R["z_std"], nan=2.55) * 100), 0, 255).astype(np.uint8)
            chunks.append((g, R["z_lo"], R["z_hi"], ids[inv.ravel()], zs, R["src"]))
            log(f"tile {i}_{j}: {len(g)} ranges, palette {len(pal_rows)}")
    g = np.concatenate([c[0] for c in chunks])
    o = np.argsort(g, kind="stable")                          # cells in order, top first kept within a cell
    cols = [np.concatenate([c[k] for c in chunks])[o] for k in range(1, 6)]
    start = np.zeros(W * H + 1, np.int64)
    start[1:] = np.cumsum(counts)
    assert start[-1] < 2 ** 32
    out.mkdir(parents=True, exist_ok=True)
    arrays = {"start": start.astype(np.uint32), "z_lo": cols[0], "z_hi": cols[1], "pal": cols[2], "z_std_cm": cols[3],
              "src": cols[4]}
    for k, v in arrays.items():
        np.ascontiguousarray(v.astype(FIELDS[k])).tofile(out / f"{k}.bin")
    P = np.stack(pal_rows)
    P.tofile(out / "palette_logodds.bin")
    pm = np.array(pal_meta, np.int64)
    pm[:, 0].astype(np.uint32).tofile(out / "palette_class_set.bin")
    pm[:, 1].astype(np.uint8).tofile(out / "palette_lethal.bin")
    pm[:, 2].astype(np.int8).tofile(out / "palette_material.bin")
    pm[:, 3].astype(np.uint8).tofile(out / "palette_osm.bin")
    E0, N0 = i0 * ts["grid"]["tile_m"], j0 * ts["grid"]["tile_m"]
    meta = {
        "format": "hound column store v1", "epsg": ts["grid"]["epsg"], "E0": float(E0), "N0": float(N0),
        "res": ts["grid"]["res"], "width": W, "height": H, "n_ranges": int(start[-1]), "n_palette": len(pal_rows),
        "tiles": {"i": [i0, i1], "j": [j0, j1]}, "source_root": str(root), "sources": sources,
        "unclipped": list(unclipped), "clip_m": clip_m, "material_source": material_source,
        "semantic_z_tol": semantic_z_tol, "mat_conf": mat_conf,
        "osm": {"path": str(osm), "rules": str(osm_rules), "conf": osm_conf, "names": ["none"] + osm_names} if osm else None,
        "concepts": list(classes.concepts),
        "concepts_sha": classes.concepts_sha, "logodds_scale": 32.0, "prior_cap": [classes.prior_lo, classes.prior_hi],
        "classes": {c["id"]: c["name"] for c in classes.items},
        "files": {**{k: {"dtype": np.dtype(FIELDS[k]).str, "count": int(len(v))} for k, v in arrays.items()},
                  "palette_logodds": {"dtype": "|i1", "shape": list(P.shape)},
                  "palette_class_set": {"dtype": "<u4"}, "palette_lethal": {"dtype": "|u1"},
                  "palette_material": {"dtype": "|i1"}, "palette_osm": {"dtype": "|u1"}},
        "layout": "cell = row * width + col, row north from N0, col east from E0; ranges of a cell top first",
    }
    yaml.safe_dump(meta, open(out / "store.yaml", "w"), sort_keys=False, width=120)
    # concept<TAB>phrase|phrase|...: the mapper matches its active prompt phrases (lower case) to palette columns
    names = {k: [k] for k in classes.concepts}
    for ph, k in classes.phrase_to_concept.items():
        if ph not in names[k]:
            names[k].append(ph)
    with open(out / "concepts.tsv", "w") as f:
        for k in classes.concepts:
            f.write(k + "\t" + "|".join(names[k]) + "\n")
    return meta


def load_store(path):
    path = Path(path)
    meta = yaml.safe_load(open(path / "store.yaml"))
    d = {k: np.fromfile(path / f"{k}.bin", FIELDS[k]) for k in FIELDS}
    d["palette_logodds"] = np.fromfile(path / "palette_logodds.bin", np.int8).reshape(meta["n_palette"], -1)
    d["palette_class_set"] = np.fromfile(path / "palette_class_set.bin", np.uint32)
    d["palette_lethal"] = np.fromfile(path / "palette_lethal.bin", np.uint8)
    d["palette_material"] = np.fromfile(path / "palette_material.bin", np.int8)
    return meta, d
