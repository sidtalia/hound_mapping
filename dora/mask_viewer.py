#!/usr/bin/env python3
"""Live viser view of the mask layer (dora node): the elevation map as a point cloud, cells coloured by the bits of the
enabled prompts. A cell with several enabled bits gets the mean of their colours; grey = seen, no enabled bit. Display only.

Inputs:  local_map, mask_map (paired by stamp_ns), tick (dora timer: GUI commands also go out while the bag is paused)
Output:  bag_control  Arrow string "pause" / "play" (bag_source.py input "control")
GUI:     play/pause, layer (floor / column), hide cells without an enabled bit, all on / all off, one checkbox per prompt,
         and a key image (colour, prompt, cells in the current map) for the enabled prompts that have cells.
Config:  JSON named by $HOUND_VIEWER_CONFIG: {"port": 8080, "stride": 2, "max_hz": 2}
"""
import colorsys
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
STRIDE, MAX_HZ = max(1, int(cfg.get("stride", 2))), float(cfg.get("max_hz", 2.0))
GREY = np.array([150, 150, 150], np.float32)


def palette(n):
    """n distinct colours: golden-ratio hues, alternating saturation and value."""
    out = []
    for c in range(n):
        r, g, b = colorsys.hsv_to_rgb((c * 0.618034) % 1.0, 0.9 if c % 2 == 0 else 0.55, 1.0 if c % 4 < 2 else 0.75)
        out.append((r * 255, g * 255, b * 255))
    return np.array(out, np.float32)


def key_image(rows):
    """rows: [(rgb, label)] -> uint8 RGB image, one line per row."""
    h = 20
    img = np.full((max(1, len(rows)) * h + 4, 320, 3), 255, np.uint8)
    for i, (rgb, label) in enumerate(rows):
        y = 2 + i * h
        cv2.rectangle(img, (4, y + 3), (20, y + h - 3), tuple(int(v) for v in rgb), -1)
        cv2.putText(img, label, (28, y + h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img


server = viser.ViserServer(host="0.0.0.0", port=int(cfg.get("port", 8080)))
lock = threading.Lock()
state = {"pair": None, "cmd": None, "paused": False, "dirty": False, "n_local": 0, "n_mask": 0}
b_play = server.gui.add_button("pause")
d_layer = server.gui.add_dropdown("layer", ["floor", "column"], initial_value="floor")
c_hide = server.gui.add_checkbox("hide cells without an enabled bit", False)
b_all, b_none = server.gui.add_button("all on"), server.gui.add_button("all off")
info = server.gui.add_markdown("waiting for the first mask_map ...")
key = server.gui.add_image(key_image([]), label="key")
checks, colors = [], None


@b_play.on_click
def _(_):
    with lock:
        state["paused"] = not state["paused"]
        state["cmd"] = "pause" if state["paused"] else "play"
    b_play.label = "play" if state["paused"] else "pause"


def set_all(v):
    for c in checks:
        c.value = v
    mark_dirty()


def mark_dirty(_=None):
    with lock:
        state["dirty"] = True


b_all.on_click(lambda _: set_all(True))
b_none.on_click(lambda _: set_all(False))
d_layer.on_update(mark_dirty)
c_hide.on_update(mark_dirty)


def make_checks(channels):
    global colors
    colors = palette(len(channels))
    with server.gui.add_folder("prompts"):
        for name in channels:
            c = server.gui.add_checkbox(name, True)
            c.on_update(mark_dirty)
            checks.append(c)


def redraw(lm, mm):
    if lm["elevation"].shape != mm["floor_bits"].shape:
        info.content = f"grid mismatch: local_map {lm['elevation'].shape} vs mask_map {mm['floor_bits'].shape}"
        return
    st = STRIDE
    elev = lm["elevation"].astype(np.float32)[::st, ::st]
    h, w = elev.shape
    res = float(mm["resolution"]) * st
    ox, oy, oz = (float(v) for v in mm["origin"])
    X, Y = np.meshgrid(ox + (np.arange(w) + 0.5) * res, oy + (np.arange(h) + 0.5) * res)
    bits = mm["floor_bits" if d_layer.value == "floor" else "column_bits"].astype(np.uint64)[::st, ::st]
    seen = mm["weight"][::st, ::st] > 0
    enabled = [k for k, c in enumerate(checks) if c.value]
    acc, cnt, rows = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32), []
    for k in enabled:
        m = ((bits >> np.uint64(k)) & np.uint64(1)).astype(bool)
        n = int(m.sum())
        if n:
            acc[m] += colors[k]
            cnt[m] += 1
            rows.append((colors[k], f"{checks[k].label}  {n}"))
    has = cnt > 0
    col = np.where(has[..., None], acc / np.maximum(cnt, 1)[..., None], GREY)
    keep = np.isfinite(elev) & (has if c_hide.value else (seen | has))
    pts = np.stack([X[keep], Y[keep], elev[keep]], 1).astype(np.float32)
    server.scene.add_point_cloud("/map", pts, col[keep].astype(np.uint8), point_size=res, point_shape="square")
    server.scene.add_frame("/map_centre", axes_length=0.6, axes_radius=0.03, position=(ox + w * res / 2, oy + h * res / 2, oz))
    key.image = key_image(rows)
    info.content = (f"{'**paused**' if state['paused'] else 'playing'}, {d_layer.value} layer, stamp {int(mm['stamp_ns']) * 1e-9:.1f} s  \n"
                    f"local_map {state['n_local']}, mask_map {state['n_mask']}; {len(enabled)} of {len(checks)} prompts on, "
                    f"{len(rows)} with cells; multi-bit cells {int((cnt > 1).sum())}")


node = Node()
recent, last_draw, last_status, n_draw, draw_ms = {}, 0.0, time.perf_counter(), 0, 0.0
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
    if ev["id"] == "local_map":
        _, b = decode(ev["value"])
        recent[int(b["stamp_ns"])] = b
        for k in sorted(recent)[:-8]:
            del recent[k]
        state["n_local"] += 1
    elif ev["id"] == "mask_map":
        _, b = decode(ev["value"])
        if "word" in b:  # mask_readout_file: one word, each output's name says its region, so both layers show it
            b["channels"], b["floor_bits"], b["column_bits"] = b["outputs"], b["word"], b["word"]
        state["n_mask"] += 1
        if not checks:
            make_checks([str(c) for c in b["channels"]])
        lm = recent.get(int(b["stamp_ns"]))
        if lm is not None:
            state["pair"] = (lm, b)
            state["dirty"] = True
    if state["dirty"] and state["pair"] is not None and time.perf_counter() - last_draw >= 1.0 / MAX_HZ:
        state["dirty"], last_draw = False, time.perf_counter()
        redraw(*state["pair"])
        n_draw, draw_ms = n_draw + 1, (time.perf_counter() - last_draw) * 1e3
    if time.perf_counter() - last_status >= 10.0:
        last_status = time.perf_counter()
        print(f"VIEWER_STATUS local_map {state['n_local']} mask_map {state['n_mask']} draws {n_draw} last_draw_ms {draw_ms:.0f} "
              f"paused {state['paused']}", flush=True)
