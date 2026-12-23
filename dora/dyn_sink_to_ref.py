#!/usr/bin/env python3
"""Mapper run with dyn.enabled (run_bag_dora.sh output: dyn_tracks.npz + maps/<ns>.npz with dyn_occupancy) -> the npz
layout of dyn_track_offline.py, so dyn_track_score.py scores both the same way. One "scan" per local map.
usage: dyn_sink_to_ref.py RUN_DIR OUT.npz"""
import sys
from pathlib import Path

import numpy as np

run, out = Path(sys.argv[1]), sys.argv[2]
z = np.load(run / "dyn_tracks.npz")
stamps, rows = z["stamps"], z["rows"]
if "counts" in z:  # rows of map i: counts[i] (sink with counts)
    k = np.repeat(np.arange(len(stamps)), z["counts"])
else:  # older sink: walk the maps in order (map stamps are not monotonic: never searchsorted)
    k = np.zeros(len(rows), np.int64)
    rs = rows[:, 0].astype(np.int64)
    j = 0
    for i, sns in enumerate(stamps):
        while j < len(rs) and abs(rs[j] - sns) < 1000:  # float64 rows: ns rounded by up to 256
            k[j] = i
            j += 1
    assert j == len(rs), f"rows not in map order ({j} of {len(rs)})"
tracks = np.column_stack([k, rows[:, 1:]])
maps = sorted((int(p.stem), p) for p in (run / "maps").glob("*.npz"))
occ, ost, org = [], [], []
for ns, p in maps:
    m = np.load(p)
    if "dyn_occupancy" in m:
        occ.append(m["dyn_occupancy"]), ost.append(ns), org.append(m["origin"][:2])
res = float(np.load(maps[0][1])["resolution"]) if maps else 0.05
tim = {}
for line in open(run / "timings.jsonl"):
    import json
    r = json.loads(line)
    for key, v in r.items():
        if key.startswith(("dyn_", "integrate_ms", "loop1_ms", "loop2_ms", "serialize_ms", "bev_ms")):
            tim.setdefault(key, []).append(v)
np.savez_compressed(out, stamps=stamps, tracks=tracks, dets=np.zeros((0, 8)), occ=np.array(occ, np.uint8), occ_stamp=np.array(ost, np.int64),
                    occ_origin=np.array(org), occ_res=res, classes=z["classes"])
print(f"{len(stamps)} maps, {len(rows)} track rows, {len(occ)} saved layers")
for key in sorted(tim):
    v = np.array(tim[key], float)
    print(f"  {key:18s} mean {v.mean():7.2f}  p95 {np.percentile(v, 95):7.2f}  max {v.max():7.2f}")
