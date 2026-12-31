#!/usr/bin/env python3
"""dora node: replays recorded mask_bits (NNNNNN.npz files, for example from hound_mujoco tools/dyn_inject.py) in place of
dora_yoloe, timed by the bag clock.

Input  clock      bag_source clock (stamp_ns = bag time reached).
Output mask_bits  each recorded message once the bag time reaches its leader stamp + MASK_BITS_LATENCY_S (default 0.07 s:
                  16 ms glass to glass + ~50 ms YOLOE end to end, Sid's measurements), in stamp order. Cameras carry bits, K and,
                  when recorded, the instance word (inst, instances).
Env: MASK_BITS_PLAY_DIR (NNNNNN.npz + meta.json), MASK_BITS_LATENCY_S."""
import json
import os
from pathlib import Path

import numpy as np
from dora import Node

from perception_models.dora_io import decode, encode_mask_bits

d = Path(os.environ["MASK_BITS_PLAY_DIR"])
lat = float(os.environ.get("MASK_BITS_LATENCY_S", "0.07"))
meta = json.load(open(d / "meta.json"))
files = sorted(d.glob("[0-9]*.npz"))
stamps = np.array([float(np.load(f)["stamp"]) for f in files])
order = np.argsort(stamps, kind="stable")
print(f"[mask_bits_player] {len(files)} messages from {d}, latency {lat} s", flush=True)


def message(f):
    z = np.load(f)
    cams, i = [], 0
    while f"cam{i}_name" in z:
        p = f"cam{i}_"
        c = {"name": str(z[p + "name"]), "stamp": float(z[p + "stamp"]), "height": int(z[p + "bits"].shape[0]),
             "width": int(z[p + "bits"].shape[1]), "bits": z[p + "bits"]}
        if p + "K" in z:
            c["K"] = z[p + "K"]
        if p + "inst" in z:
            c["inst"] = z[p + "inst"]
            c["instances"] = {"id": z[p + "inst_id"], "prompt_idx": z[p + "inst_prompt"], "score": z[p + "inst_score"],
                              "box": z[p + "inst_box"].reshape(-1, 4)}
        cams.append(c)
        i += 1
    return encode_mask_bits(stamp=float(z["stamp"]), channels=meta["channels"], prompt_version=int(z["prompt_version"]), cameras=cams)


node = Node()
nxt = 0
for ev in node:
    if ev["type"] != "INPUT" or ev["id"] != "clock":
        continue
    now = int(decode(ev["value"])[1]["stamp_ns"]) * 1e-9
    while nxt < len(order) and stamps[order[nxt]] + lat <= now:
        node.send_output("mask_bits", message(files[order[nxt]]))
        nxt += 1
        if nxt % 200 == 0:
            print(f"[mask_bits_player] sent {nxt}", flush=True)
print(f"[mask_bits_player] done: sent {nxt} of {len(files)}", flush=True)
