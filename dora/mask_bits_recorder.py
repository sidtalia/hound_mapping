#!/usr/bin/env python3
"""dora sink: saves every mask_bits message (dora_yoloe) to $MASK_BITS_RECORD_DIR, one compressed npz per message.

  NNNNNN.npz  per camera i (name order as received): cam{i}_name, cam{i}_stamp (s), cam{i}_bits uint64 [H,W],
              cam{i}_K f64 [3,3] (if sent), and with the instance word: cam{i}_inst uint64 [H,W],
              cam{i}_inst_id / _inst_prompt int32 [M], cam{i}_inst_score f32 [M], cam{i}_inst_box f32 [M,4] (grid xyxy);
              stamp (leader frame, s), prompt_version
  meta.json   channels (bit order) and prompt_version of the first message; channel changes are logged in it
Replayed by the dynamic-object test source in place of the YOLOE node (bag 0830 recording on the Jetson)."""
import json
import os
import time
from pathlib import Path

import numpy as np
from dora import Node

from perception_models.dora_io import decode

out = Path(os.environ["MASK_BITS_RECORD_DIR"])
out.mkdir(parents=True, exist_ok=True)
meta = {"channels": None, "prompt_version": None, "changes": [], "n": 0}
n = 0
t0 = time.time()
for ev in Node():
    if ev["type"] != "INPUT":
        continue
    _, b = decode(ev["value"])
    if meta["channels"] is None:
        meta["channels"], meta["prompt_version"] = list(b["channels"]), int(b["prompt_version"])
    elif list(b["channels"]) != meta["channels"] or int(b["prompt_version"]) != meta["prompt_version"]:
        meta["changes"].append({"index": n, "channels": list(b["channels"]), "prompt_version": int(b["prompt_version"])})
    arrs = {"stamp": np.float64(b["stamp"]), "prompt_version": np.int64(b["prompt_version"])}
    for i, c in enumerate(b["cameras"]):
        p = f"cam{i}_"
        arrs[p + "name"] = np.array(c["name"])
        arrs[p + "stamp"] = np.float64(c["stamp"])
        arrs[p + "bits"] = np.asarray(c["bits"], np.uint64)
        if c.get("K") is not None:
            arrs[p + "K"] = np.asarray(c["K"], np.float64).reshape(3, 3)
        if c.get("inst") is not None:
            arrs[p + "inst"] = np.asarray(c["inst"], np.uint64)
            ins = c["instances"]
            arrs[p + "inst_id"] = np.asarray(ins["id"], np.int32)
            arrs[p + "inst_prompt"] = np.asarray(ins["prompt_idx"], np.int32)
            arrs[p + "inst_score"] = np.asarray(ins["score"], np.float32)
            arrs[p + "inst_box"] = np.asarray(ins["box"], np.float32).reshape(-1, 4)
    np.savez_compressed(out / f"{n:06d}.npz", **arrs)
    n += 1
    if n % 100 == 0:
        print(f"[mask_bits_recorder] {n} messages, {n / (time.time() - t0):.1f} Hz", flush=True)
    meta["n"] = n
    if n % 50 == 1:
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
(out / "meta.json").write_text(json.dumps(meta, indent=1))
print(f"[mask_bits_recorder] done: {n} messages in {out}", flush=True)
