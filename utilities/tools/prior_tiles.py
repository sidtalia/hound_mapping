#!/usr/bin/env python3
"""Prior tile sets: build from sources, query a sliced + composed window, list a tile set.

usage:
  prior_tiles.py build CONFIG.yaml [--only bag,dep3]
  prior_tiles.py query ROOT (--lat LAT --lon LON | --E E --N N) --z Z_REF [--rule mapper|clearance]
                       [--follow dep3 [--sigma 5]] [--out window.npz] [--png window.png]
  prior_tiles.py info ROOT
  prior_tiles.py compare ROOT EXPORT_DIR ALIGN.json --clear-h 0.42 [--rule ...] [--follow dep3]

compare: checks a tile set against an export_prior.py grid (map frame): every export cell is taken to UTM and the
window (robot at the export's centre, z_ref = ground there + clear-h) is sampled there. Reports coverage, elevation
difference on cells both call free, and lethal agreement.

query: loads the 3 x 3 tiles around the point (TileLoader, as the robot would), slices every source at Z_REF with
the tile set's mapper parameters and picks per-pixel winners. Z_REF is in the tile set's vertical datum and plays the
role of the mapper's clearing_z; where it comes from is up to the caller.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from hound_prior_build.builder import build  # noqa: E402
from hound_prior.loader import TileLoader  # noqa: E402


def png(w, classes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    ext = [w["E0"], w["E0"] + w["elev"].shape[1] * w["res"], w["N0"], w["N0"] + w["elev"].shape[0] * w["res"]]
    fig, ax = plt.subplots(1, 4, figsize=(22, 6), constrained_layout=True)
    im = ax[0].imshow(w["elev"], origin="lower", extent=ext, cmap="terrain")
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="elev (m)")
    ax[0].set_title(f"elevation at z_ref {w['z_ref']:.2f} ({w['rule']} rule)")
    names = [c["name"] for c in classes.items]
    cols = plt.cm.tab20(np.linspace(0, 1, 20))[:len(names)]
    lab = np.where(w["label"] == 255, np.nan, w["label"].astype(float))
    ax[1].imshow(lab, origin="lower", extent=ext, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(names) - 0.5,
                 interpolation="nearest")
    present = sorted(set(np.unique(w["label"])) - {255})
    ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cols[i]) for i in present],
                 labels=[names[i] for i in present], loc="upper right", fontsize=8)
    ax[1].set_title("label (semantic winner)")
    ax[2].imshow(np.where(np.isnan(w["elev"]), np.nan, w["lethal"]), origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1)
    ax[2].set_title("lethal (black) / free (white)")
    src = w["sources"]
    g = np.where(w["win_geometry"] < 0, np.nan, w["win_geometry"].astype(float))
    ax[3].imshow(g, origin="lower", extent=ext, cmap=ListedColormap(plt.cm.Set2.colors[:len(src)]),
                 vmin=-0.5, vmax=len(src) - 0.5, interpolation="nearest")
    ax[3].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=plt.cm.Set2.colors[i]) for i in range(len(src))], labels=src,
                 loc="upper right", fontsize=8)
    ax[3].set_title("geometry winner")
    for a in ax:
        a.set_xlabel("E (m, UTM)")
    fig.savefig(path, dpi=90)


def compare(a):
    import json
    from hound_prior.grid import LocalEN
    ex = Path(a.export)
    M = yaml.safe_load(open(ex / "prior.yaml"))
    rd = lambda k: np.fromfile(ex / M["layers"][k]["file"], "<f4").reshape(M["height"], M["width"])
    elev, leth = rd("elev"), rd("lethal")
    X, Y = np.meshgrid(M["origin_x"] + (np.arange(M["width"]) + 0.5) * M["resolution"],
                       M["origin_y"] + (np.arange(M["height"]) + 0.5) * M["resolution"])
    T = M["transform"]
    th = np.radians(T["yaw_deg"])
    o = T["origin_en"]
    e, n = np.cos(th) * X - np.sin(th) * Y + o[0], np.sin(th) * X + np.cos(th) * Y + o[1]
    pl = T["plane"]
    zw = elev + T["z0"] + pl[0] + pl[1] * e + pl[2] * n + T["b_med"]
    f = np.isfinite(elev)
    A = json.load(open(a.align))
    loc = LocalEN(A["ref_lat"], A["ref_lon"])
    L = TileLoader(a.root, rule=a.rule)
    if a.follow:
        L.follow = {"source": a.follow, "sigma_m": a.sigma}
    lat, lon = loc.to_ll(e[f], n[f])
    E, N = (np.asarray(v) for v in L.grid.to_utm(lat, lon))
    Ec, Nc = float(np.median(E)), float(np.median(N))
    L.update(Ec, Nc, wait=True)
    k = np.argmin((E - Ec) ** 2 + (N - Nc) ** 2)
    z_ref = float(zw[f][k]) + a.clear_h
    w = L.window(z_ref)
    L.close()
    r = np.floor((N - w["N0"]) / w["res"]).astype(int)
    cc = np.floor((E - w["E0"]) / w["res"]).astype(int)
    S = w["elev"].shape[0]
    inb = (r >= 0) & (r < S) & (cc >= 0) & (cc < S)
    we, wl = np.full(len(E), np.nan), np.full(len(E), np.nan)
    we[inb], wl[inb] = w["elev"][r[inb], cc[inb]], w["lethal"][r[inb], cc[inb]]
    cov = np.isfinite(we)
    ze, le = zw[f], leth[f]
    both_free = cov & (le == 1) & (wl == 1)
    d = we[both_free] - ze[both_free]
    rob = 1.4826 * np.median(np.abs(d - np.median(d)))
    agree = (wl[cov] == le[cov]).mean()
    print(f"rule {w['rule']}, follow {w['follow']}, z_ref {z_ref:.2f} (ground {z_ref - a.clear_h:.2f} + {a.clear_h})")
    print(f"  coverage of export cells: {cov.mean():.3f} ({cov.sum() * M['resolution'] ** 2:.0f} of {len(E) * M['resolution'] ** 2:.0f} m2)")
    print(f"  elev tiles - export on cells both free: median {np.median(d):+.3f} m, robust std {rob:.3f}, "
          f"|d| > 0.1 m: {(np.abs(d) > 0.1).mean():.3f} (n {len(d)})")
    print(f"  lethal agreement on covered cells: {agree:.3f}; export lethal & tiles free {((le == 0) & (wl == 1) & cov).sum() * M['resolution'] ** 2:.0f} m2, "
          f"export free & tiles lethal {((le == 1) & (wl == 0) & cov).sum() * M['resolution'] ** 2:.0f} m2")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("config")
    b.add_argument("--only", default=None)
    q = sp.add_parser("query")
    q.add_argument("root")
    for k in ("lat", "lon", "E", "N"):
        q.add_argument(f"--{k}", type=float)
    q.add_argument("--z", type=float, required=True)
    q.add_argument("--rule", default=None)
    q.add_argument("--follow", default=None, help="terrain-following reference source (e.g. dep3)")
    q.add_argument("--sigma", type=float, default=5.0)
    q.add_argument("--out", default=None)
    q.add_argument("--png", default=None)
    i = sp.add_parser("info")
    i.add_argument("root")
    c = sp.add_parser("compare")
    c.add_argument("root")
    c.add_argument("export")
    c.add_argument("align")
    c.add_argument("--clear-h", type=float, default=0.42)
    c.add_argument("--rule", default=None)
    c.add_argument("--follow", default=None)
    c.add_argument("--sigma", type=float, default=5.0)
    a = ap.parse_args()
    if a.cmd == "build":
        print(build(a.config, a.only.split(",") if a.only else None))
    elif a.cmd == "query":
        L = TileLoader(a.root, rule=a.rule)
        if a.follow:
            L.follow = {"source": a.follow, "sigma_m": a.sigma}
        E, N = (a.E, a.N) if a.E is not None else L.grid.to_utm(a.lat, a.lon)
        L.update(E, N, wait=True)
        w = L.window(a.z)
        L.close()
        f = np.isfinite(w["elev"])
        res2 = w["res"] ** 2
        names = [c["name"] for c in L.classes.items]
        lab = {names[k]: round(float((w["label"] == k).sum() * res2), 1) for k in np.unique(w["label"]) if k != 255}
        print(f"window E0 {w['E0']:.1f} N0 {w['N0']:.1f} ({w['elev'].shape[1]} px, {w['res']} m), z_ref {a.z:.2f}, "
              f"rule {w['rule']}; prior on {f.sum() * res2:.0f} m2, lethal {((w['lethal'] == 0) & f).sum() * res2:.0f} m2")
        print("geometry winners (m2):", {s: round(float((w['win_geometry'] == k).sum() * res2), 1) for k, s in enumerate(w["sources"])})
        print("labels (m2):", lab)
        if a.out:
            np.savez_compressed(a.out, **{k: v for k, v in w.items() if isinstance(v, np.ndarray)},
                                E0=w["E0"], N0=w["N0"], res=w["res"], z_ref=w["z_ref"], rule=w["rule"], sources=w["sources"])
        if a.png:
            png(w, L.classes, a.png)
    elif a.cmd == "compare":
        compare(a)
    else:
        root = Path(a.root)
        ts = yaml.safe_load(open(root / "tileset.yaml"))
        print(yaml.safe_dump({k: ts[k] for k in ("grid", "slice", "priority")}, sort_keys=False))
        for s in ts["sources"]:
            d = root / s
            if d.is_dir():
                files = list(d.glob("*.npz"))
                print(f"{s:10s} {len(files):4d} tiles {sum(p.stat().st_size for p in files) / 1e6:7.1f} MB")


if __name__ == "__main__":
    main()
