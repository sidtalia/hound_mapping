#!/usr/bin/env python3
"""Live viser view of two mapper configs on the same bag (dora node): both local maps as point clouds side by side,
coloured by elevation on one shared scale. By default only cells the TSDF observed are drawn (observed > 0); inpainted
cells can be shown in grey. The pair shown is the newest stamp both mappers have published. Display only.

Inputs:  local_map_a, local_map_b, tick (dora timer: the pause command also goes out while the bag is paused)
Output:  bag_control  Arrow string "pause" / "play" (bag_source.py input "control")
Config:  JSON named by $HOUND_VIEWER_CONFIG: {"port": 8080, "stride": 1, "max_hz": 2, "label_a": "...", "label_b": "...", "gap_m": 2.0}
"""
import json
import os
import threading
import time

import cv2
import numpy as np
import pyarrow as pa
import viser
from dora import Node

from perception_models.dora_io import decode

cfg = json.load(open(os.environ["HOUND_VIEWER_CONFIG"]))
STRIDE, MAX_HZ, GAP = max(1, int(cfg.get("stride", 1))), float(cfg.get("max_hz", 2.0)), float(cfg.get("gap_m", 2.0))
LABELS = {"a": cfg.get("label_a", "a"), "b": cfg.get("label_b", "b")}

server = viser.ViserServer(host="0.0.0.0", port=int(cfg.get("port", 8080)))
lock = threading.Lock()
state = {"cmd": None, "paused": False, "dirty": False, "n": {"a": 0, "b": 0}}
b_play = server.gui.add_button("pause")
c_inpaint = server.gui.add_checkbox("show inpainted (unobserved) cells in grey", False)
info = server.gui.add_markdown("waiting for maps from both mappers ...")


@b_play.on_click
def _(_):
    with lock:
        state["paused"] = not state["paused"]
        state["cmd"] = "pause" if state["paused"] else "play"
    b_play.label = "play" if state["paused"] else "pause"


@c_inpaint.on_update
def _(_):
    with lock:
        state["dirty"] = True


def cloud(lm, dx, lo, hi):
    st = STRIDE
    elev = lm["elevation"].astype(np.float32)[::st, ::st]
    obs = lm["observed"][::st, ::st] > 0
    h, w = elev.shape
    res = float(lm["resolution"]) * st
    ox, oy = float(lm["origin"][0]), float(lm["origin"][1])
    X, Y = np.meshgrid(ox + dx + (np.arange(w) + 0.5) * res, oy + (np.arange(h) + 0.5) * res)
    t = np.clip((elev - lo) / max(hi - lo, 1e-3), 0, 1)
    col = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1].astype(np.uint8)
    col[~obs] = 150
    keep = np.isfinite(elev) & (obs | c_inpaint.value)
    pts = np.stack([X[keep], Y[keep], elev[keep]], 1).astype(np.float32)
    return pts, col[keep], res, (ox + dx + w * res / 2, oy + h * res / 2), obs.mean()


def redraw(a, b):
    obs_elev = np.concatenate([m["elevation"][m["observed"] > 0].ravel() for m in (a, b)])
    lo, hi = np.percentile(obs_elev, [2, 98]) if obs_elev.size else (-1.0, 1.0)
    dx = a["elevation"].shape[1] * float(a["resolution"]) + GAP  # map b sits one map width + gap to the +x side
    lines = []
    for name, lm, off in (("a", a, 0.0), ("b", b, dx)):
        pts, col, res, (cx, cy), frac = cloud(lm, off, lo, hi)
        server.scene.add_point_cloud(f"/{name}/map", pts, col, point_size=res, point_shape="square")
        server.scene.add_label(f"/{name}/label", LABELS[name], position=(cx, cy + lm["elevation"].shape[0] * float(lm["resolution"]) / 2 + 0.5, float(np.nanmax(pts[:, 2])) + 0.5 if len(pts) else 0.0))
        lines.append(f"**{name}**: {LABELS[name]}: observed {frac:.3f} of cells, {state['n'][name]} maps")
    info.content = (f"{'**paused**' if state['paused'] else 'playing'}, stamp {int(a['stamp_ns']) * 1e-9:.1f} s, "
                    f"elevation colour {lo:.2f} .. {hi:.2f} m  \n" + "  \n".join(lines))


node = Node()
recent = {"a": {}, "b": {}}
last_draw, last_status, n_draw, draw_ms, shown = 0.0, time.perf_counter(), 0, 0.0, None
print(f"VIEWER_READY port {cfg.get('port', 8080)}", flush=True)
for ev in node:
    if ev is None or ev.get("type") == "STOP":
        break
    if ev["type"] != "INPUT":
        continue
    with lock:
        cmd, state["cmd"] = state["cmd"], None
    if cmd:
        node.send_output("bag_control", pa.array([cmd]))
    if ev["id"] in ("local_map_a", "local_map_b"):
        name = ev["id"][-1]
        _, m = decode(ev["value"])
        recent[name][int(m["stamp_ns"])] = m
        for k in sorted(recent[name])[:-16]:
            del recent[name][k]
        state["n"][name] += 1
        common = set(recent["a"]) & set(recent["b"])
        if common and max(common) != shown:
            shown, state["dirty"] = max(common), True
    if state["dirty"] and shown in recent["a"] and shown in recent["b"] and time.perf_counter() - last_draw >= 1.0 / MAX_HZ:
        state["dirty"], last_draw = False, time.perf_counter()
        redraw(recent["a"][shown], recent["b"][shown])
        n_draw, draw_ms = n_draw + 1, (time.perf_counter() - last_draw) * 1e3
    if time.perf_counter() - last_status >= 10.0:
        last_status = time.perf_counter()
        print(f"VIEWER_STATUS a {state['n']['a']} b {state['n']['b']} draws {n_draw} last_draw_ms {draw_ms:.0f} paused {state['paused']}", flush=True)
