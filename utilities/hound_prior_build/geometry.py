"""Triangles -> column intervals in global cell indices (gx = floor(E / res), gy = floor(N / res)).

Two passes, so that both solids and thin or vertical parts end up in the columns:
  rays     a vertical ray through every cell centre under a non-steep triangle (|n_z| >= steep_nz). Per element and
           cell, hits sorted upward: a bottom-facing hit followed by a top-facing hit is a solid interval; a top-facing
           hit on its own is an open surface (interval [z - step, z]). Exact heights for floors, treads, slabs.
  samples  steep triangles (walls, risers, glass) are sampled at spacing min(res, step) / 2; per cell and z-bin the
           samples give an interval [z_min, z_max]. Vertical rays never hit these faces, so this is what makes a
           thin wall or a riser show up in its columns.
Elements must have consistent winding (outward normals); an element with negative signed volume is flipped.
"""
import numpy as np
from . import require

RUN_FIELDS = ("gx", "gy", "z_lo", "z_hi", "label", "material")
OPT_FIELDS = ("z_std", "conf")          # optional per-run values; NaN (or absent) = the source's per-label default


def _empty():
    return {k: np.zeros(0, np.int64 if k in ("gx", "gy") else (np.float64 if k.startswith("z") else np.int16))
            for k in RUN_FIELDS}


def cat_runs(rs):
    rs = [r for r in rs if len(r["gx"])]
    if not rs:
        return _empty()
    out = {k: np.concatenate([r[k] for r in rs]) for k in RUN_FIELDS}
    for k in OPT_FIELDS:
        if any(k in r for r in rs):
            out[k] = np.concatenate([r[k] if k in r else np.full(len(r["gx"]), np.nan) for r in rs])
    return out


def disk(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) <= r * r


def raster_paths(items, g0, W, H, res, fill):
    """Rasterise world-frame polylines [(P (k,2), closed)] onto the (H, W) cell grid whose cell (0,0) is global cell g0.
    Lines mark every cell they cross; with fill, closed paths also fill the cells whose centre is inside."""
    require("matplotlib", "build")
    from matplotlib.path import Path as MPath
    m = np.zeros((H, W), bool)
    for P, closed in items:
        q = P / res - g0                               # continuous cell coords
        seg = np.diff(q, axis=0)
        L = np.maximum(np.ceil(np.linalg.norm(seg, axis=1) * 2).astype(int), 1)
        base = np.concatenate([np.repeat(q[:-1], L, axis=0), q[-1:]])
        d = np.concatenate([np.repeat(seg, L, axis=0), [[0, 0]]])
        off = np.concatenate([np.concatenate([np.linspace(0, 1, k, endpoint=False) for k in L]), [0.0]])
        pts = base + d * off[:, None]
        ij = np.floor(pts).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
        m[ij[ok, 1], ij[ok, 0]] = True
        if fill and closed and len(P) >= 3:
            m |= poly_mask(P, g0, W, H, res)
    return m


def poly_mask(P, g0, W, H, res, holes=()):
    """Cells whose centre is inside the world-frame polygon P (minus holes)."""
    require("matplotlib", "build")
    from matplotlib.path import Path as MPath
    m = np.zeros((H, W), bool)
    q = np.asarray(P, float) / res - g0
    lo, hi = np.floor(q.min(0)).astype(int), np.ceil(q.max(0)).astype(int)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, [W - 1, H - 1])
    if (hi < lo).any():
        return m
    xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    c = np.column_stack([xs.ravel() + 0.5, ys.ravel() + 0.5])
    inside = MPath(q).contains_points(c)
    for h in holes:
        inside &= ~MPath(np.asarray(h, float) / res - g0).contains_points(c)
    m[ys.ravel()[inside], xs.ravel()[inside]] = True
    return m


def orient_elements(V, F, elem):
    """Flip elements whose signed volume is negative (inside-out winding)."""
    F = F.copy()
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    tot = np.zeros(elem.max() + 1)
    np.add.at(tot, elem, vol6)
    flip = tot[elem] < 0
    F[flip] = F[flip][:, ::-1]
    return F


def raster_cells(tri_xy, res, budget=20_000_000):
    """Cell centres inside each triangle's xy projection. Yields (tri index, gx, gy, barycentric (k,3))."""
    T = len(tri_xy)
    if T == 0:
        return
    lo = np.floor(tri_xy.min(1) / res - 0.5).astype(np.int64) + 1     # first centre >= min
    hi = np.floor(tri_xy.max(1) / res - 0.5).astype(np.int64)         # last centre <= max
    nx, ny = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0), np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    cnt = nx * ny
    order = np.nonzero(cnt > 0)[0]
    csum = np.cumsum(cnt[order])
    s = 0
    while s < len(order):
        e = int(np.searchsorted(csum, (csum[s - 1] if s else 0) + budget, side="right"))
        e = max(e, s + 1)
        t = order[s:e]
        c = cnt[t]
        ti = np.repeat(t, c)
        k = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        gx = lo[ti, 0] + k % nx[ti]
        gy = lo[ti, 1] + k // nx[ti]
        p = np.stack([(gx + 0.5) * res, (gy + 0.5) * res], 1)
        A, B, C = tri_xy[ti, 0], tri_xy[ti, 1], tri_xy[ti, 2]
        v0, v1, v2 = B - A, C - A, p - A
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            w1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            w2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            w0 = 1 - w1 - w2
            eps = -1e-9
            ok = (w0 >= eps) & (w1 >= eps) & (w2 >= eps) & (np.abs(den) > 1e-12)
        yield ti[ok], gx[ok], gy[ok], np.stack([w0[ok], w1[ok], w2[ok]], 1)
        s = e


def _split_long(tri, idx, maxlen, clip=None):
    """Bisect triangles on their longest edge until every edge is <= maxlen; with clip (x0, y0, x1, y1) drop pieces
    whose bbox misses it. Returns (pieces (k,3,3), source face index (k,))."""
    out_t, out_i = [tri[:0]], [idx[:0]]
    while len(tri):
        if clip is not None:
            lo, hi = tri[:, :, :2].min(1), tri[:, :, :2].max(1)
            k = (hi[:, 0] >= clip[0]) & (lo[:, 0] <= clip[2]) & (hi[:, 1] >= clip[1]) & (lo[:, 1] <= clip[3])
            tri, idx = tri[k], idx[k]
        e = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)       # edge j: vertex j -> j+1
        done = e.max(1) <= maxlen
        out_t.append(tri[done])
        out_i.append(idx[done])
        t, i, j = tri[~done], idx[~done], e[~done].argmax(1)
        r = np.arange(len(t))
        a, b, c = t[r, j], t[r, (j + 1) % 3], t[r, (j + 2) % 3]
        mid = (a + b) / 2
        tri = np.concatenate([np.stack([a, mid, c], 1), np.stack([mid, b, c], 1)])
        idx = np.concatenate([i, i])
    return np.concatenate(out_t), np.concatenate(out_i)


def triangles_to_runs(V, F, face_label, face_mat, elem, res, step, steep_nz=0.2, clip=None):
    """V (k,3) world metres (E, N, z abs); F (m,3); per-face label (class id), material, element id.
    clip (x0, y0, x1, y1) world metres: only steep-face samples inside it are made (the caller keeps its own cells)."""
    if len(F) == 0:
        return _empty()
    F = orient_elements(V, F, elem)
    tri = V[F]                                   # (m,3,3)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    good = ln > 1e-12
    nz = np.where(good, nrm[:, 2] / np.where(good, ln, 1), 0.0)
    flat = good & (np.abs(nz) >= steep_nz)
    steep = good & ~flat
    out = []
    # --- rays through cell centres under non-steep faces
    fi = np.nonzero(flat)[0]
    hits = []
    for ti, gx, gy, w in raster_cells(tri[fi][:, :, :2], res):
        f = fi[ti]
        z = np.einsum("ij,ij->i", w, tri[f][:, :, 2])
        hits.append((f, gx, gy, z))
    if hits:
        f = np.concatenate([h[0] for h in hits])
        gx = np.concatenate([h[1] for h in hits])
        gy = np.concatenate([h[2] for h in hits])
        z = np.concatenate([h[3] for h in hits])
        up = nz[f] > 0
        el = elem[f]
        o = np.lexsort((z, gy, gx, el))
        f, gx, gy, z, up, el = f[o], gx[o], gy[o], z[o], up[o], el[o]
        same = np.zeros(len(f), bool)
        same[1:] = (el[1:] == el[:-1]) & (gx[1:] == gx[:-1]) & (gy[1:] == gy[:-1])
        # drop duplicate hits on shared edges (same group, same facing, same z)
        dup = np.zeros(len(f), bool)
        dup[1:] = same[1:] & (up[1:] == up[:-1]) & (np.abs(z[1:] - z[:-1]) < 1e-4)
        keep = ~dup
        f, gx, gy, z, up, el = f[keep], gx[keep], gy[keep], z[keep], up[keep], el[keep]
        same = np.zeros(len(f), bool)
        same[1:] = (el[1:] == el[:-1]) & (gx[1:] == gx[:-1]) & (gy[1:] == gy[:-1])
        prev_bottom = np.zeros(len(f), bool)
        prev_bottom[1:] = same[1:] & ~up[:-1]
        solid = up & prev_bottom                       # interval [z[i-1], z[i]]
        lone_top = up & ~prev_bottom
        nxt_top = np.zeros(len(f), bool)
        nxt_top[:-1] = same[1:] & up[1:]
        lone_bottom = ~up & ~nxt_top
        i = np.nonzero(solid)[0]
        out.append({"gx": gx[i], "gy": gy[i], "z_lo": z[i - 1], "z_hi": z[i], "label": face_label[f[i]],
                    "material": face_mat[f[i]]})
        for m, dlo, dhi in ((lone_top, -step, 0.0), (lone_bottom, 0.0, step)):
            i = np.nonzero(m)[0]
            out.append({"gx": gx[i], "gy": gy[i], "z_lo": z[i] + dlo, "z_hi": z[i] + dhi, "label": face_label[f[i]],
                        "material": face_mat[f[i]]})
    # --- samples on steep faces. A plane piece meets a cell's column in one z range, so samples are reduced to one
    # interval per (cell, piece) chunk by chunk (memory scales with wall cells, not samples), then the touching
    # intervals of a cell are joined (a 30 m open wall is one run); the top-most member's label is kept
    si = np.nonzero(steep)[0]
    if len(si):
        h = min(res, step) / 2
        # long thin faces (terrain skirts, tall walls) would need (edge / h)^2 samples: bisect to <= 1 m first
        stri, sidx = _split_long(tri[si], si, 1.0, clip)
        edge = np.max(np.linalg.norm(stri - np.roll(stri, 1, axis=1), axis=2), axis=1)
        sub = np.maximum(np.ceil(edge / h).astype(np.int64), 1)
        parts = []
        for sval in np.unique(sub):
            ids = np.nonzero(sub == sval)[0]
            a_, b_ = np.meshgrid(np.arange(sval + 1), np.arange(sval + 1))
            m = (a_ + b_) <= sval
            Bb = np.stack([a_[m], b_[m]], 1) / sval
            Bw = np.column_stack([1 - Bb.sum(1), Bb])          # (P,3)
            chunk = max(1, 4_000_000 // len(Bw))
            for c0 in range(0, len(ids), chunk):
                t = ids[c0:c0 + chunk]
                P = np.einsum("pk,tkd->tpd", Bw, stri[t]).reshape(-1, 3)
                piece = np.repeat(t, len(Bw))
                gx = np.floor(P[:, 0] / res).astype(np.int64)
                gy = np.floor(P[:, 1] / res).astype(np.int64)
                if clip is not None:
                    k = (P[:, 0] >= clip[0]) & (P[:, 0] <= clip[2]) & (P[:, 1] >= clip[1]) & (P[:, 1] <= clip[3])
                    gx, gy, piece, P = gx[k], gy[k], piece[k], P[k]
                if len(gx) == 0:
                    continue
                o = np.lexsort((piece, gy, gx))
                gx, gy, piece, z = gx[o], gy[o], piece[o], P[o, 2]
                new = np.ones(len(gx), bool)
                new[1:] = (gx[1:] != gx[:-1]) | (gy[1:] != gy[:-1]) | (piece[1:] != piece[:-1])
                g = np.cumsum(new) - 1
                zl = np.full(g[-1] + 1, np.inf)
                np.minimum.at(zl, g, z)
                zh = np.full(g[-1] + 1, -np.inf)
                np.maximum.at(zh, g, z)
                parts.append((gx[new], gy[new], zl, zh, sidx[piece[new]]))
        if parts:
            gx, gy, zl, zh, fidx = (np.concatenate(v) for v in zip(*parts))
            o = np.lexsort((zl, gy, gx))
            gx, gy, zl, zh, fidx = gx[o], gy[o], zl[o], zh[o], fidx[o]
            span = float(np.abs(np.concatenate([zl, zh])).max()) * 4 + 10.0
            cid = np.cumsum(np.r_[True, (gx[1:] != gx[:-1]) | (gy[1:] != gy[:-1])]) - 1
            run_hi = np.maximum.accumulate(zh + cid * span) - cid * span
            new = np.ones(len(gx), bool)
            new[1:] = (cid[1:] != cid[:-1]) | (zl[1:] > run_hi[:-1] + 0.6 * res)
            g = np.cumsum(new) - 1
            glo = np.full(g[-1] + 1, np.inf)
            np.minimum.at(glo, g, zl)
            ghi = np.full(g[-1] + 1, -np.inf)
            np.maximum.at(ghi, g, zh)
            top = np.zeros(g[-1] + 1, np.int64)               # member with the highest z_hi
            oo = np.lexsort((zh, g))
            top[g[oo]] = oo
            out.append({"gx": gx[new], "gy": gy[new], "z_lo": glo, "z_hi": ghi, "label": face_label[fidx[top]],
                        "material": face_mat[fidx[top]]})
    return cat_runs(out)


def runs_to_tiles(runs, grid, source, conf, z_std, classes, meta=None):
    """Split global-cell runs into ColumnTiles keyed by tile; conf / z_std scalars or per-label arrays (256,)."""
    from hound_prior.columns import from_runs
    n = grid.n
    if len(runs["gx"]) == 0:
        return {}
    ti, tj = runs["gx"] // n, runs["gy"] // n
    lab = runs["label"].astype(np.int64)
    cf = np.asarray(conf, np.float32)
    cf = cf[lab] if cf.ndim else np.full(len(lab), float(cf), np.float32)
    zs = np.asarray(z_std, np.float32)
    zs = zs[lab] if zs.ndim else np.full(len(lab), float(zs), np.float32)
    for k, arr in (("conf", cf), ("z_std", zs)):          # per-run values override the per-label defaults
        if k in runs:
            v = np.asarray(runs[k], np.float32)
            arr[:] = np.where(np.isnan(v), arr, v)
    tiles = {}
    keys = np.stack([ti, tj], 1)
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uk) + 1))
    for k, key in enumerate(uk):
        idx = order[bounds[k]:bounds[k + 1]]
        cell = (runs["gy"][idx] - key[1] * n) * n + (runs["gx"][idx] - key[0] * n)
        tiles[(int(key[0]), int(key[1]))] = from_runs(
            (int(key[0]), int(key[1])), n, source, cell, runs["z_lo"][idx], runs["z_hi"][idx], zs[idx], lab[idx],
            cf[idx], runs["material"][idx], classes.rank, meta, merge_eps=0.6 * grid.res)
    return tiles
