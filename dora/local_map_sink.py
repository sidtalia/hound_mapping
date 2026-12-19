#!/usr/bin/env python3
"""Consumer for local_map (+ feature_map): logs timings of every map, saves the first map of every `save_every_s` bag
seconds as npz. For feature_map: one stats row per map in features.jsonl, and the last one as last_feature_map.npz.
With feature_save_every_s > 0, the first feature_map of every feature_save_every_s bag seconds is also saved with its
local_map as frames/<stamp_ns>.npz (elevation f16, costmap u8, observed u8 when the node sends it, floor/column_max/weight
f16, channels) for view_feature_maps.py.
Config: JSON named by $HOUND_SINK_CONFIG: {"out_dir": ..., "save_every_s": 1.0, "feature_save_every_s": 0}"""
import json
import os
import time
from pathlib import Path

import numpy as np
from dora import Node

from perception_models.dora_io import decode

cfg = json.load(open(os.environ["HOUND_SINK_CONFIG"]))
out = Path(cfg["out_dir"])
(out / "maps").mkdir(parents=True, exist_ok=True)
every = int(float(cfg.get("save_every_s", 1.0)) * 1e9)
feat_every = int(float(cfg.get("feature_save_every_s", 0)) * 1e9)
if feat_every:
    (out / "frames").mkdir(exist_ok=True)
recent = {}  # stamp_ns -> local_map body, to pair with the feature_map of the same stamp (sent right after it)
fbucket, nsaved = None, 0
log = open(out / "timings.jsonl", "w")
flog = None
bucket, n, nf, t0, last_feat = None, 0, 0, None, None
for ev in Node():
    if ev is None or ev.get("type") == "STOP":
        break
    if ev["type"] != "INPUT":
        continue
    if ev["id"] == "feature_map":
        _, b = decode(ev["value"])
        w = b["weight"].astype(np.float32)
        seen = w > 0
        fl = b["floor"].astype(np.float32)
        row = {"stamp_ns": int(b["stamp_ns"]), "channels": list(b["channels"]), "cells": int(w.size), "floor_cells": int(seen.sum()),
               "floor_mean": [float(fl[k][seen].mean()) if seen.any() else 0.0 for k in range(fl.shape[0])],
               "colmax_cells": int((b["column_max"].astype(np.float32).max(0) > 0).sum()),
               **{k: v for k, v in (ev.get("metadata") or {}).items() if isinstance(v, (int, float))}}
        flog = flog or open(out / "features.jsonl", "w")
        flog.write(json.dumps(row) + "\n"); flog.flush()
        last_feat = b
        nf += 1
        ns = int(b["stamp_ns"])
        if feat_every and ns // feat_every != fbucket and ns in recent:
            fbucket = ns // feat_every
            lm = recent[ns]
            np.savez_compressed(out / "frames" / f"{ns}.npz", stamp_ns=ns, origin=b["origin"], resolution=b["resolution"],
                                elevation=lm["elevation"].astype(np.float16),
                                costmap=np.clip(np.rint(lm["costmap"]), 0, 255).astype(np.uint8),
                                **({"observed": lm["observed"].astype(np.uint8)} if "observed" in lm else {}),
                                floor=b["floor"], column_max=b["column_max"], weight=b["weight"], channels=np.array(b["channels"]))
            nsaved += 1
        continue
    if ev["id"] != "local_map":
        continue
    _, b = decode(ev["value"])
    now = time.time()
    t0 = t0 or now
    ns = int(b["stamp_ns"])
    row = {"stamp_ns": ns, "wall_s": now - t0, **{k: v for k, v in (ev.get("metadata") or {}).items() if isinstance(v, (int, float))}}
    log.write(json.dumps(row) + "\n"); log.flush()
    n += 1
    if feat_every:
        recent[ns] = b
        for k in sorted(recent)[:-4]:
            del recent[k]
    if ns // every != bucket:
        bucket = ns // every
        np.savez_compressed(out / "maps" / f"{ns}.npz", elevation=b["elevation"], costmap=b["costmap"], origin=b["origin"], resolution=b["resolution"])
if last_feat is not None:
    np.savez_compressed(out / "last_feature_map.npz", **{k: last_feat[k] for k in ("stamp_ns", "origin", "resolution", "floor", "column_max", "weight")},
                        channels=np.array(last_feat["channels"]))
print("SINK_DONE maps", n, "feature_maps", nf, "frames", nsaved, flush=True)
