#!/usr/bin/env python3
"""Consumer for local_map (+ feature_map, + mask_map): logs timings of every map, saves the first map of every `save_every_s` bag
seconds as npz. For feature_map: one stats row per map in features.jsonl, and the last one as last_feature_map.npz.
With feature_save_every_s > 0, the first feature_map of every feature_save_every_s bag seconds is also saved with its
local_map as frames/<stamp_ns>.npz (elevation f16, costmap u8, observed u8 when the node sends it, floor/column_max/weight
f16, channels) for view_feature_maps.py. With the mapper's dynamic-agent sidecar: dyn_occupancy in maps/<ns>.npz and
every map's tracks in dyn_tracks.npz (rows: stamp_ns, id, cls, confirmed, x y yaw v omega, pos_sigma, z, height). mask_map: one row per map in masks.jsonl (cells per bit), the last one as
last_mask_map.npz, and with feature_save_every_s > 0 also frames/<stamp_ns>_mask.npz (floor_bits, column_bits u64; or
word u64 + outputs when the node runs with a mask readout sidecar).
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
dyn_rows, dyn_stamps, dyn_counts = [], [], []  # dynamic-agent sidecar of every local_map
recent = {}  # stamp_ns -> local_map body, to pair with the feature_map of the same stamp (sent right after it)
# "fast_frames": true (for videos: a mask frame per map): frames/*_mask.npz written by 4 threads at zlib level 1, and the
# last 32 local maps kept for pairing, so the sink keeps up with the mapper
fast = bool(cfg.get("fast_frames", False))
n_recent = 32 if fast else 4
if fast:
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(4)


def save_frame(path, **arrs):
    if not fast:
        np.savez_compressed(path, **arrs)
        return
    arrs = {k: np.array(v) for k, v in arrs.items()}  # own copies: the writer runs later

    def write():
        tmp = str(path) + ".tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for k, v in arrs.items():
                with z.open(k + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, v, allow_pickle=False)
        os.replace(tmp, path)

    pool.submit(write)


fbucket, nsaved = None, 0
log = open(out / "timings.jsonl", "w")
flog = mlog = None
bucket, n, nf, t0, last_feat = None, 0, 0, None, None
mbucket, nm, last_mask = None, 0, None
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
    if ev["id"] == "mask_map":
        # mask layer: one uint64 per cell, bit c = channels[c] (log-odds above the threshold)
        _, b = decode(ev["value"])
        w = b["weight"]
        seen = w > 0
        chans = list(b["channels"])
        bit = lambda a, c: ((a >> np.uint64(c)) & np.uint64(1)).astype(bool)
        row = {"stamp_ns": int(b["stamp_ns"]), "channels": chans, "cells": int(w.size), "floor_cells": int(seen.sum()),
               **{k: v for k, v in (ev.get("metadata") or {}).items() if isinstance(v, (int, float))}}
        if "word" in b:  # one-word readout (mask_readout_file): bit k = outputs[k]
            wd, outs = b["word"].astype(np.uint64), list(b["outputs"])
            row.update(outputs=outs, word_cells_per_bit=[int(bit(wd, k).sum()) for k in range(len(outs))])
            bits = {"word": b["word"], "outputs": np.array(outs)}
        else:
            fb, cb = b["floor_bits"].astype(np.uint64), b["column_bits"].astype(np.uint64)
            row.update(floor_cells_per_channel=[int(bit(fb, c).sum()) for c in range(len(chans))],
                       column_cells_per_channel=[int(bit(cb, c).sum()) for c in range(len(chans))])
            bits = {"floor_bits": b["floor_bits"], "column_bits": b["column_bits"]}
        mlog = mlog or open(out / "masks.jsonl", "w")
        mlog.write(json.dumps(row) + "\n"); mlog.flush()
        last_mask = (b, bits)
        nm += 1
        ns = int(b["stamp_ns"])
        if feat_every and ns // feat_every != mbucket and ns in recent:
            mbucket = ns // feat_every
            lm = recent[ns]
            save_frame(out / "frames" / f"{ns}_mask.npz", stamp_ns=ns, origin=b["origin"], resolution=b["resolution"],
                                elevation=lm["elevation"].astype(np.float16),
                                costmap=np.clip(np.rint(lm["costmap"]), 0, 255).astype(np.uint8),
                                **({"observed": lm["observed"].astype(np.uint8)} if "observed" in lm else {}),
                                **({"elevation_std": lm["elevation_std"].astype(np.float16)} if "elevation_std" in lm else {}),
                                **bits, weight=w, channels=np.array(chans),
                                **({"floor_logodds": b["floor_logodds"]} if "floor_logodds" in b else {}))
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
        for k in sorted(recent)[:-n_recent]:
            del recent[k]
    if ns // every != bucket:
        bucket = ns // every
        np.savez_compressed(out / "maps" / f"{ns}.npz", elevation=b["elevation"], costmap=b["costmap"], origin=b["origin"], resolution=b["resolution"],
                            **({"observed": b["observed"].astype(np.uint8)} if "observed" in b else {}),
                            **({"elevation_std": b["elevation_std"]} if "elevation_std" in b else {}),
                            **({"dyn_occupancy": b["dyn_occupancy"]} if "dyn_occupancy" in b else {}))
    if "dyn_tracks" in b:  # every map's tracks (at the map stamp) -> dyn_tracks.npz at the end
        tr = b["dyn_tracks"]
        nT = len(tr["id"])
        dyn_rows.append(np.column_stack([np.full(nT, ns, np.float64), tr["id"], tr["cls"], tr["confirmed"], tr["state"].reshape(nT, 5),
                                         tr["pos_sigma"], tr["z"], tr["height"]]) if nT else np.zeros((0, 12)))
        dyn_stamps.append(ns)
        dyn_counts.append(nT)
if last_feat is not None:
    np.savez_compressed(out / "last_feature_map.npz", **{k: last_feat[k] for k in ("stamp_ns", "origin", "resolution", "floor", "column_max", "weight")},
                        channels=np.array(last_feat["channels"]))
if last_mask is not None:
    lb, lbits = last_mask
    np.savez_compressed(out / "last_mask_map.npz", **{k: lb[k] for k in ("stamp_ns", "origin", "resolution", "weight")}, **lbits,
                        channels=np.array(lb["channels"]))
if fast:
    pool.shutdown(wait=True)
if dyn_stamps:
    np.savez_compressed(out / "dyn_tracks.npz", stamps=np.array(dyn_stamps, np.int64), counts=np.array(dyn_counts, np.int64),
                        rows=np.concatenate(dyn_rows),
                        columns=np.array(["stamp_ns", "id", "cls", "confirmed", "x", "y", "yaw", "v", "omega", "pos_sigma", "z", "height"]),
                        classes=np.array(["person", "bicycle", "car", "truck"]))
print("SINK_DONE maps", n, "feature_maps", nf, "mask_maps", nm, "frames", nsaved, flush=True)
