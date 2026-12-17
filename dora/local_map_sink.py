#!/usr/bin/env python3
"""Consumer for local_map: logs timings of every map, saves the first map of every `save_every_s` bag seconds as npz.
Config: JSON named by $HOUND_SINK_CONFIG: {"out_dir": ..., "save_every_s": 1.0}"""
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
log = open(out / "timings.jsonl", "w")
bucket, n, t0 = None, 0, None
for ev in Node():
    if ev is None or ev.get("type") == "STOP":
        break
    if ev["type"] != "INPUT" or ev["id"] != "local_map":
        continue
    _, b = decode(ev["value"])
    now = time.time()
    t0 = t0 or now
    ns = int(b["stamp_ns"])
    row = {"stamp_ns": ns, "wall_s": now - t0, **{k: v for k, v in (ev.get("metadata") or {}).items() if isinstance(v, (int, float))}}
    log.write(json.dumps(row) + "\n"); log.flush()
    n += 1
    if ns // every != bucket:
        bucket = ns // every
        np.savez_compressed(out / "maps" / f"{ns}.npz", elevation=b["elevation"], costmap=b["costmap"], origin=b["origin"], resolution=b["resolution"])
print("SINK_DONE maps", n, flush=True)
