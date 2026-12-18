#!/usr/bin/env python3
"""viser viewer for saved feature maps: the elevation map as a point cloud, coloured by one soft-map feature.

  view_feature_maps.py FRAMES_DIR [--port 8080] [--stride 1]

FRAMES_DIR holds the frames/<stamp_ns>.npz files that local_map_sink.py writes with feature_save_every_s
(run_bag_dora.sh SOFT=1 FEATURE_SAVE_EVERY_S=0.5). Controls: frame slider, layer (floor / column_max / cost /
elevation), feature channel, "hide cells without feature", and "per-feature color scale" (on: viridis spans 0 .. the
channel's 99th percentile of nonzero values over all frames; off: 0..1). Grey = no feature. Display only.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import viser

# viridis, 9 stops (matplotlib values), interpolated linearly
_VIRIDIS = np.array([[68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142], [33, 144, 141],
                     [39, 173, 129], [92, 200, 99], [170, 220, 50], [253, 231, 37]], np.float32)
GREY = np.array([150, 150, 150], np.uint8)


def viridis(v):
    x = np.clip(np.nan_to_num(v), 0.0, 1.0) * (len(_VIRIDIS) - 1)
    i = np.minimum(x.astype(np.int32), len(_VIRIDIS) - 2)
    f = (x - i)[:, None]
    return (_VIRIDIS[i] * (1 - f) + _VIRIDIS[i + 1] * f).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--stride", type=int, default=1, help="use every n-th cell (fewer points)")
    a = ap.parse_args()
    files = sorted(Path(a.frames_dir).glob("*.npz"), key=lambda p: int(p.stem))
    if not files:
        raise SystemExit(f"no frames in {a.frames_dir}")
    channels = [str(c) for c in np.load(files[0])["channels"]]
    t0 = int(files[0].stem)
    cache = {}
    # display only: per layer and channel, the 99th percentile of the nonzero values over all frames
    # (histogram with 4096 bins over 0..1, so memory stays small)
    nb = 4096
    hist = {"floor": np.zeros((len(channels), nb), np.int64), "column_max": np.zeros((len(channels), nb), np.int64)}
    for p in files:
        z = np.load(p)
        for layer, hh in hist.items():
            a3 = z[layer].astype(np.float32)
            for k in range(len(channels)):
                x = a3[k]
                hh[k] += np.bincount(np.minimum((x[x > 0] * nb).astype(np.int64), nb - 1), minlength=nb)
    p99 = {layer: [float(np.searchsorted(np.cumsum(c), 0.99 * c.sum()) + 1) / nb if c.sum() else 1.0 for c in hh]
           for layer, hh in hist.items()}

    def frame(i):
        if i not in cache:
            z = np.load(files[i])
            cache.clear()  # keep one frame in memory
            cache[i] = {k: z[k] for k in z.files}
        return cache[i]

    server = viser.ViserServer(host="0.0.0.0", port=a.port)
    s_frame = server.gui.add_slider("frame", 0, len(files) - 1, 1, 0)
    d_layer = server.gui.add_dropdown("layer", ["floor", "column_max", "cost", "elevation"], initial_value="floor")
    d_chan = server.gui.add_dropdown("feature", channels, initial_value=channels[0])
    c_hide = server.gui.add_checkbox("hide cells without feature", False)
    c_scale = server.gui.add_checkbox("per-feature color scale (p99, all frames)", True)
    info = server.gui.add_markdown("")

    def redraw(_=None):
        f = frame(int(s_frame.value))
        st = max(1, a.stride)
        elev = f["elevation"].astype(np.float32)[::st, ::st]
        h, w = elev.shape
        res = float(f["resolution"]) * st
        ox, oy, oz = (float(v) for v in f["origin"])
        xs = ox + (np.arange(w) + 0.5) * res
        ys = oy + (np.arange(h) + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
        pts = np.stack([X.ravel(), Y.ravel(), elev.ravel()], 1)
        k = channels.index(d_chan.value)
        layer = d_layer.value
        if layer in ("floor", "column_max"):
            v = f[layer][k].astype(np.float32)[::st, ::st].ravel()
            has = (f["weight"].astype(np.float32)[::st, ::st].ravel() > 0) if layer == "floor" else \
                  (f["column_max"].astype(np.float32).max(0)[::st, ::st].ravel() > 0)
            top = max(p99[layer][k], 1e-3) if c_scale.value else 1.0
            col = viridis(v / top)
            col[~has] = GREY
            label = f"{layer} / {d_chan.value}: mean {v[has].mean():.3f}, max {v[has].max():.3f} over {has.mean():.1%} of cells" \
                if has.any() else f"{layer} / {d_chan.value}: no feature"
            label += f"  \ncolor scale 0 .. {top:.3f}"
        elif layer == "cost":
            v = f["costmap"].astype(np.float32)[::st, ::st].ravel() / 255.0  # 255 free .. 0 lethal
            col, has = viridis(v), np.ones(v.shape, bool)
            label = "cost (yellow = free, purple = lethal)"
        else:
            e = elev.ravel()
            lo, hi = np.percentile(e, [2, 98])
            col, has = viridis((e - lo) / max(hi - lo, 1e-3)), np.ones(e.shape, bool)
            label = f"elevation {lo:.2f} .. {hi:.2f} m"
        if c_hide.value:
            pts, col = pts[has], col[has]
        server.scene.add_point_cloud("/map", pts.astype(np.float32), col, point_size=res, point_shape="square")
        server.scene.add_frame("/map_centre", axes_length=0.6, axes_radius=0.03,
                               position=(ox + w * res / 2, oy + h * res / 2, oz))
        info.content = (f"**{files[int(s_frame.value)].name}**  t = {(int(files[int(s_frame.value)].stem) - t0) * 1e-9:.1f} s  \n"
                        f"{label}")

    for g in (s_frame, d_layer, d_chan, c_hide, c_scale):
        g.on_update(redraw)
    redraw()
    print(f"VIEWER_READY {len(files)} frames, channels {channels}, p99 {p99}, http://<this machine>:{a.port}", flush=True)
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
