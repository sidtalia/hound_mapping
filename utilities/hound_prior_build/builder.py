"""Build per-source tile sets from a tile-set config (see utilities/configs/tiles_*.yaml).

Layout on disk:
  <root>/tileset.yaml               grid, classes, slice parameters, priority, sources (with input sha256)
  <root>/<source>/<i>_<j>.npz       ColumnTile (columns.py)
  <root>/<source>/index.yaml        tile keys, adapter metadata
Sources are built independently; winners are picked per pixel at load time (compose.py).
"""
import hashlib
import shutil
from pathlib import Path

import numpy as np
import yaml

from hound_prior.classes import Classes, resolve
from .geometry import runs_to_tiles
from hound_prior.grid import TileGrid


def _sha(p):
    p = Path(p)
    if p.is_dir():                                        # a data release folder: hash its manifest
        h = hashlib.sha256()
        for f in ("VERSION", "SHA256SUMS", "frames.json"):
            if (p / f).exists():
                h.update((p / f).read_bytes())
        return h.hexdigest()[:16]
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _per_label(v, classes, default):
    """Scalar, or {class name: value} -> (256,) array."""
    if v is None:
        v = default
    if isinstance(v, dict):
        a = np.full(256, float(v.get("default", default if not isinstance(default, dict) else 0.0)), np.float32)
        for k, x in v.items():
            if k != "default":
                a[classes.id(k)] = float(x)
        return a
    return float(v)


def build(cfg_path, only=None, log=print):
    cfg = yaml.safe_load(open(cfg_path))
    from hound_prior import columns
    columns.SPLIT_TOUCHING_LABELS = bool(cfg.get("split_touching_labels", False))
    grid = TileGrid(**cfg["grid"])
    classes = Classes(cfg.get("classes"))
    root = Path(cfg["root"])
    root.mkdir(parents=True, exist_ok=True)
    from .adapters import dxf, hallpass, ifc, mesh, terrain
    run_adapters = {"ifc": ifc.ifc_runs, "dxf": dxf.dxf_runs, "mesh": mesh.mesh_runs, "hallpass": hallpass.hallpass_runs}
    from .adapters import points
    tile_adapters = {"heightfield": terrain.heightfield_tiles, "bag": terrain.bag_tiles, "points": points.als_tiles}
    summary = {}
    for scfg in cfg["sources"]:
        name = scfg["name"]
        if only and name not in only:
            continue
        log(f"source {name} ({scfg['type']})")
        if scfg["type"] in run_adapters:
            parts = scfg.get("files") or [scfg]            # several files (e.g. one DXF per storey) -> one source
            conf = _per_label(scfg.get("conf"), classes, 4.6)
            zstd = _per_label(scfg.get("z_std"), classes, 0.03)
            from .geometry import cat_runs

            def clip(r):
                if not cfg.get("region"):
                    return r
                E0, N0, E1, N1 = (np.asarray(cfg["region"], float) / grid.res).astype(np.int64)
                keep = (r["gx"] >= E0) & (r["gx"] < E1) & (r["gy"] >= N0) & (r["gy"] < N1)
                return {k: v[keep] for k, v in r.items()}

            blocks = scfg["type"] == "mesh" and len(parts) == 1    # mesh blocks are tile-aligned: tile them one by one
            runs, metas = [], []
            for p in parts:
                r, m = run_adapters[scfg["type"]]({**scfg, **p, "_region": cfg.get("region"), "_blocks": blocks},
                                                  grid, classes, log)
                runs.append(r)
                metas.append(m)
            if blocks:
                tiles = {}
                parts_runs, marks = runs[0]["blocks"], runs[0]["marks"]   # marks can touch any tile: merged in
                while parts_runs:
                    r = clip(parts_runs.pop(0))
                    tb = runs_to_tiles(r, grid, name, conf, zstd, classes)
                    if marks is not None and len(marks["gx"]):
                        n = grid.n
                        mk = np.isin((marks["gx"] // n) * 10**7 + marks["gy"] // n, [k[0] * 10**7 + k[1] for k in tb])
                        if mk.any():
                            sub = {k: v[mk] for k, v in marks.items()}
                            marks = {k: v[~mk] for k, v in marks.items()}
                            tb = runs_to_tiles(cat_runs([r, sub]), grid, name, conf, zstd, classes)
                    tiles.update(tb)
                if marks is not None and len(marks["gx"]):
                    tiles.update(runs_to_tiles(clip(marks), grid, name, conf, zstd, classes))
            else:
                tiles = runs_to_tiles(clip(cat_runs(runs)), grid, name, conf, zstd, classes)
            meta = metas if len(metas) > 1 else metas[0]
        else:
            tiles, meta = tile_adapters[scfg["type"]](
                {**scfg, "_region": cfg.get("region"), "_conf": _per_label(scfg.get("conf"), classes, 2.0),
                 "_z_std": _per_label(scfg.get("z_std"), classes, 0.3)}, grid, classes, log)
        d = root / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        for key, t in tiles.items():
            t.save(d / f"{key[0]}_{key[1]}.npz")
        paths = [p.get("path") for p in (scfg.get("files") or [scfg])] + \
            [scfg.get(k) for k in ("gp", "struct", "material", "struct_feat", "align")]
        inputs = {str(p): _sha(p) for p in paths if p}
        idx = {"source": name, "type": scfg["type"], "keys": sorted([list(k) for k in tiles]), "inputs_sha256_16": inputs,
               "meta": meta}
        with open(d / "index.yaml", "w") as f:
            yaml.safe_dump(idx, f, sort_keys=False, default_flow_style=None)
        mb = sum((d / f"{k[0]}_{k[1]}.npz").stat().st_size for k in tiles) / 1e6
        log(f"  -> {len(tiles)} tiles, {mb:.1f} MB")
        summary[name] = {"tiles": len(tiles), "MB": round(mb, 2)}
    ts = {k: cfg[k] for k in ("grid", "classes", "slice", "priority", "split_touching_labels") if k in cfg}
    sl = dict(cfg.get("slice", {}))
    if sl.get("mapper_params"):                           # resolve, so the tile set is self-contained
        from dataclasses import asdict
        from hound_prior.slicer import SliceParams
        P = SliceParams.from_mapper_yaml(sl["mapper_params"], sl.get("rule", "mapper"))
        ts["slice"] = {**asdict(P), "from_mapper_params": str(sl["mapper_params"]),
                       "mapper_params_sha256_16": _sha(sl["mapper_params"])}
    ts["semantic_z_tol"] = cfg.get("semantic_z_tol", 0.3)
    ts["loader"] = cfg.get("loader", {"hysteresis": 0.25})
    ts["sources"] = [s["name"] for s in cfg["sources"]]
    ts["classes_copy"] = "prior_classes.yaml"
    shutil.copy(resolve(cfg.get("classes")), root / "prior_classes.yaml")
    with open(root / "tileset.yaml", "w") as f:
        f.write("# Prior tile set (hound_mapping hound_prior_build). Built from " + str(cfg_path) + "\n")
        yaml.safe_dump(ts, f, sort_keys=False, default_flow_style=None)
    return summary
