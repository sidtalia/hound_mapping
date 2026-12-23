"""Dynamic agents (person, bicycle, car, truck): lidar detections from the YOLOE instance word, CTRV EKF tracks, and a
dynamic layer on the local-map grid. No dora here: dyn_tracker.py (dora node) and dyn_track_offline.py (bag replay on a
desktop) both drive DynTracker.

Per lidar scan (on_lidar):
  1. points -> odom with the odometry pose at each point's time (5 bins over the scan);
  2. ground: drop points less than ground_clear_m above the ground grid (local-map elevation, min-filtered over
     ground_window_m so an agent that made it into the elevation does not lift its own ground), and points far above it;
     The scan then waits (max_wait_s at most) for a mask frame at or after its time from every camera: masks arrive ~0.07 s
     after their frame and the newest one at scan time is often 0.2 s old, too stale for a walking person;
  3. mask detections: every camera's mask frame nearest the scan (within mask_window_s): project the points
     into the 90 x 160 instance word (slot 0 = best-scoring instance at the pixel); per instance, keep the nearest range
     cluster (masks bleed onto the background), shift the visible-surface centroid by the class's depth offset;
     detections of one class closer than merge_m (seen by two cameras) are merged;
  4. gate detections (tracker -> lidar feedback): a confirmed track with no mask detection this scan takes the points
     inside its predicted footprint (+ margin + 2 sigma) as its detection, so a track keeps updating outside the cameras'
     view (up to gate_only_max_s after its last mask detection);
  5. tracks: CTRV EKF, state (x, y, yaw, v, omega), v and omega start at 0; two-point start (yaw and v from the first two
     detections); Hungarian association on position Mahalanobis distance (same class only); confirmed after
     confirm_hits hits; deleted after max_coast_s without an update.
Per local map (on_local_map): ground grid update; dynamic layer = confirmed tracks rasterised on the local-map grid:
  255 = footprint now, lower = predicted footprint over the next horizon_s (inflated by the position uncertainty).
All stamps: ns (int) or s (float) since epoch; frames: odom (the odometry's parent frame)."""
import math
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None
    from scipy.ndimage import minimum_filter

CLASS_NAMES = ("person", "bicycle", "car", "truck")
# shape, nominal (length, width, height), depth offset of the visible-surface centroid, accel / yaw-accel noise,
# measurement sigma, min points, max extent of a detection, max speed
CLASS_PARAMS = {
    "person": dict(shape="disk", size=(0.50, 0.50, 1.8), depth_off=0.18, sig_a=2.0, sig_wd=3.0, sig_z=0.15, min_pts=4, max_ext=1.2, vmax=3.0, wmax=2.0),
    "bicycle": dict(shape="rect", size=(1.8, 0.6, 1.2), depth_off=0.15, sig_a=2.5, sig_wd=1.5, sig_z=0.2, min_pts=4, max_ext=2.5, vmax=8.0, wmax=1.5),
    "car": dict(shape="rect", size=(0.8, 0.46, 0.3), depth_off=0.15, sig_a=3.0, sig_wd=1.5, sig_z=0.2, min_pts=4, max_ext=5.5, vmax=10.0, wmax=1.5),
    "truck": dict(shape="rect", size=(6.0, 2.5, 3.0), depth_off=0.8, sig_a=2.0, sig_wd=0.8, sig_z=0.3, min_pts=6, max_ext=12.0, vmax=15.0, wmax=0.8),
}
DEFAULTS = dict(
    min_range_m=0.3, max_range_m=25.0, ground_clear_m=0.12, max_height_m=3.5, ground_window_m=0.75, ground_every_s=0.5,
    mask_window_s=0.08, mask_keep=6, max_wait_s=0.3, range_gap_m=0.3, cluster_frac=0.2, merge_m=0.6,
    gate_margin_m=0.25, gate_min_pts=5, gate_only_max_s=4.0, static_margin_m=0.15,
    assoc_chi2=9.21, assoc_max_m=2.5, confirm_hits=3, tentative_max_miss=3, max_coast_s=2.0, max_sigma_m=1.5,
    horizon_s=1.5, horizon_step_s=0.25, max_inflate_m=0.6,
)


# ------------------------------------------------------------------ geometry
def quat_to_R(q):
    """q [..., 4] w x y z -> R [..., 3, 3]"""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def pose_to_T(p):
    """f64[7] x y z qw qx qy qz -> 4x4"""
    T = np.eye(4)
    T[:3, :3] = quat_to_R(p[3:7])
    T[:3, 3] = p[:3]
    return T


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class PoseBuffer:
    """T_odom_base over the last keep_s seconds; interpolated (position linear, quaternion nlerp)."""

    def __init__(self, keep_s=5.0):
        self.keep = keep_s
        self.t, self.p = [], []

    def add(self, t, pose7):
        self.t.append(t)
        self.p.append(np.asarray(pose7, np.float64))
        if len(self.t) > 4 and self.t[-1] - self.t[0] > self.keep:
            k = int(np.searchsorted(np.asarray(self.t), self.t[-1] - self.keep))
            del self.t[:k], self.p[:k]

    def ready(self):
        return len(self.t) >= 2

    def at(self, ts):
        """ts [n] s -> T [n, 4, 4] (clamped to the buffer)"""
        t = np.asarray(self.t)
        P = np.asarray(self.p)
        ts = np.clip(np.atleast_1d(ts), t[0], t[-1])
        i = np.clip(np.searchsorted(t, ts) - 1, 0, len(t) - 2)
        a = ((ts - t[i]) / np.maximum(t[i + 1] - t[i], 1e-9))[:, None]
        pos = P[i, :3] * (1 - a) + P[i + 1, :3] * a
        q0, q1 = P[i, 3:], P[i + 1, 3:]
        q1 = np.where((np.sum(q0 * q1, -1) < 0)[:, None], -q1, q1)
        T = np.tile(np.eye(4), (len(ts), 1, 1))
        T[:, :3, :3] = quat_to_R(q0 * (1 - a) + q1 * a)
        T[:, :3, 3] = pos
        return T


# ------------------------------------------------------------------ EKF (CTRV)
class Track:
    __slots__ = ("id", "cls", "x", "P", "t", "hits", "misses", "confirmed", "t_update", "t_mask", "first_xy", "first_t",
                 "size", "top", "n_updates")

    def __init__(self, tid, det, t):
        cp = CLASS_PARAMS[det["cls"]]
        self.id, self.cls, self.t = tid, det["cls"], t
        yaw = det["yaw"] if np.isfinite(det["yaw"]) else 0.0
        self.x = np.array([det["xy"][0], det["xy"][1], yaw, 0.0, 0.0])
        s = cp["sig_z"]
        self.P = np.diag([s * s, s * s, (0.5 if np.isfinite(det["yaw"]) else np.pi) ** 2, 1.5 ** 2, 0.5 ** 2])
        self.hits, self.misses, self.confirmed, self.n_updates = 1, 0, False, 1
        self.t_update = self.t_mask = t
        self.first_xy, self.first_t = np.array(det["xy"], float), t
        self.size = np.array(det["size"], float)
        self.top = det["top"]

    def predict(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        self.x, self.P = ctrv_predict(self.x, self.P, dt, self.cls)
        self.t = t

    def pos_sigma(self):
        return float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))


def ctrv_predict(x, P, dt, cls):
    px, py, th, v, w = x
    s0, c0 = math.sin(th), math.cos(th)
    F = np.eye(5)
    if abs(w) > 1e-3:
        th1 = th + w * dt
        s1, c1 = math.sin(th1), math.cos(th1)
        xn = np.array([px + v / w * (s1 - s0), py + v / w * (c0 - c1), th1, v, w])
        F[0, 2], F[0, 3], F[0, 4] = v / w * (c1 - c0), (s1 - s0) / w, v / (w * w) * (s0 - s1) + v * dt * c1 / w
        F[1, 2], F[1, 3], F[1, 4] = v / w * (s1 - s0), (c0 - c1) / w, v / (w * w) * (c1 - c0) + v * dt * s1 / w
    else:
        xn = np.array([px + v * c0 * dt, py + v * s0 * dt, th + w * dt, v, w])
        F[0, 2], F[0, 3], F[0, 4] = -v * s0 * dt, c0 * dt, -0.5 * v * s0 * dt * dt
        F[1, 2], F[1, 3], F[1, 4] = v * c0 * dt, s0 * dt, 0.5 * v * c0 * dt * dt
    F[2, 4] = dt
    cp = CLASS_PARAMS[cls]
    G = np.array([[0.5 * dt * dt * c0, 0], [0.5 * dt * dt * s0, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
    Q = G @ np.diag([cp["sig_a"] ** 2, cp["sig_wd"] ** 2]) @ G.T + np.diag([1e-4, 1e-4, 1e-4, 0, 0]) * dt
    xn[2] = wrap(xn[2])
    vmax = cp["vmax"]
    xn[3] = np.clip(xn[3], -vmax, vmax)
    xn[4] = np.clip(xn[4], -cp["wmax"], cp["wmax"])
    return xn, F @ P @ F.T + Q


def ekf_update(tr, z, R, H):
    """z [m], H [m,5]; yaw rows (if any) wrapped by the caller"""
    y = z - H @ tr.x
    if H.shape[0] == 3:
        y[2] = wrap(y[2])
    S = H @ tr.P @ H.T + R
    K = tr.P @ H.T @ np.linalg.inv(S)
    tr.x = tr.x + K @ y
    tr.x[2] = wrap(tr.x[2])
    tr.x[4] = np.clip(tr.x[4], -CLASS_PARAMS[tr.cls]["wmax"], CLASS_PARAMS[tr.cls]["wmax"])
    tr.P = (np.eye(5) - K @ H) @ tr.P
    tr.P = 0.5 * (tr.P + tr.P.T)
    if tr.x[3] < -0.2:  # moving backwards along yaw = moving forwards along yaw + pi
        tr.x[2], tr.x[3] = wrap(tr.x[2] + np.pi), -tr.x[3]
        J = np.diag([1.0, 1, 1, -1, 1])
        tr.P = J @ tr.P @ J


H_POS = np.array([[1.0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0]])
H_POSYAW = np.array([[1.0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0], [0, 0, 1.0, 0, 0]])


# ------------------------------------------------------------------ the tracker
class DynTracker:
    def __init__(self, cfg=None):
        self.c = dict(DEFAULTS, **(cfg or {}))
        self.poses = PoseBuffer()
        self.tf = {}  # child -> (parent, 4x4)
        self.T_base = {}  # frame -> T_base_frame (cache)
        self.masks = {}  # camera -> [(stamp s, inst u64[H,W], K, class_of_prompt, frame)], newest last
        self.queue = []  # scans waiting for the mask frames around their time
        self.now = 0.0  # newest sensor stamp seen (s)
        self.channels = None
        self.ground = None  # (origin_x, origin_y, res, ground f32[H,W] (min-filtered elevation), elevation f32[H,W])
        self.ground_t = -1e18
        self.tracks = []
        self.next_id = 1
        self.timing = {}
        self.last_dets = []

    # ---- inputs
    def on_static_tf(self, transforms):
        for tr in transforms:
            self.tf[tr["child"]] = (tr["parent"], pose_to_T(np.asarray(tr["pose"], np.float64)))
        self.T_base = {}

    def on_odometry(self, stamp_s, pose7):
        self.poses.add(stamp_s, pose7)

    def T_base_frame(self, frame):
        if frame not in self.T_base:
            T, f = np.eye(4), frame
            while f != "base_link":
                if f not in self.tf:
                    return None
                par, Tp = self.tf[f]
                T, f = Tp @ T, par
            self.T_base[frame] = T
        return self.T_base[frame]

    def on_mask_bits(self, body, frame_template="{name}_color_optical_frame"):
        ch = list(body["channels"])
        cls_of = np.full(64, -1, np.int16)
        for i, c in enumerate(ch):
            if c in CLASS_NAMES:
                cls_of[i] = CLASS_NAMES.index(c)
        for cam in body["cameras"]:
            if "inst" not in cam:
                continue
            L = self.masks.setdefault(cam["name"], [])
            L.append((float(cam["stamp"]), np.asarray(cam["inst"], np.uint64), np.asarray(cam["K"], np.float64), cls_of,
                      frame_template.replace("{name}", cam["name"])))
            del L[:-self.c["mask_keep"]]
        return self.drain()

    def on_local_map(self, stamp_s, origin, res, elevation):
        if stamp_s - self.ground_t < self.c["ground_every_s"]:
            return
        t0 = time.perf_counter()
        k = max(1, int(round(self.c["ground_window_m"] / res))) | 1
        e = np.asarray(elevation, np.float32)
        g = cv2.erode(e, np.ones((k, k), np.uint8)) if cv2 is not None else minimum_filter(e, size=k)
        self.ground = (float(origin[0]), float(origin[1]), float(res), g, e)
        self.ground_t = stamp_s
        self._tick("ground_ms", t0)

    def _tick(self, k, t0):
        self.timing[k] = self.timing.get(k, 0.0) + (time.perf_counter() - t0) * 1e3

    def ground_at(self, xy, layer=3):
        """layer 3: ground (min-filtered elevation), 4: the local map's elevation"""
        ox, oy, res = self.ground[:3]
        g = self.ground[layer]
        ix = np.floor((xy[:, 0] - ox) / res).astype(np.int64)
        iy = np.floor((xy[:, 1] - oy) / res).astype(np.int64)
        ok = (ix >= 0) & (ix < g.shape[1]) & (iy >= 0) & (iy < g.shape[0])
        out = np.full(len(xy), np.nan, np.float32)
        out[ok] = g[iy[ok], ix[ok]]
        return out

    # ---- per scan
    def on_lidar(self, stamp_ns, frame_id, pts, ptime=None):
        """transform + ground filter now, queue; -> results of the scans that became ready:
        [(stamp_ns, detections, timing)] (tracks are updated in place)"""
        c = self.c
        ts = stamp_ns * 1e-9
        self.now = max(self.now, ts + 0.1)
        if not self.poses.ready() or self.ground is None:
            return []
        T_bl = self.T_base_frame(frame_id)
        if T_bl is None:
            return []
        tim = {}
        t0 = time.perf_counter()
        pts = np.asarray(pts, np.float32)
        r = np.linalg.norm(pts, axis=1)
        keep = (r > c["min_range_m"]) & (r < c["max_range_m"])
        pts = pts[keep]
        nb = 5
        if ptime is not None and len(pts):
            pt = np.asarray(ptime, np.float32)[keep]
            b = np.clip((pt / 0.1 * nb).astype(np.int64), 0, nb - 1)
        else:
            b = np.full(len(pts), nb // 2)
        Ts = self.poses.at(ts + (np.arange(nb) + 0.5) * 0.1 / nb) @ T_bl  # T_odom_sensor per bin
        P = np.einsum("nij,nj->ni", Ts[b, :3, :3], pts.astype(np.float64)) + Ts[b, :3, 3]
        tim["transform_ms"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        gz = self.ground_at(P[:, :2])
        h = P[:, 2] - gz
        cand = np.isfinite(h) & (h > c["ground_clear_m"]) & (h < c["max_height_m"])
        hs = self.ground_at(P[cand, :2], 4) - gz[cand]  # static map height above ground under each candidate
        tim["ground_filter_ms"] = (time.perf_counter() - t0) * 1e3
        tim["n_points"], tim["n_candidates"] = int(len(pts)), int(cand.sum())
        self.queue.append(dict(stamp_ns=stamp_ns, t_mid=ts + 0.05, P=P[cand], h=h[cand], hs=hs, so=Ts[nb // 2, :3, 3], tim=tim))
        return self.drain()

    def ready(self, q):
        if self.now - q["t_mid"] > self.c["max_wait_s"]:
            return True
        return all(L[-1][0] >= q["t_mid"] - self.c["mask_window_s"] for L in self.masks.values())

    def drain(self):
        out = []
        while self.queue and self.ready(self.queue[0]):
            q = self.queue.pop(0)
            out.append((q["stamp_ns"], self.process(q), q["tim"]))
        return out

    def process(self, q):
        self.timing = q["tim"]
        P, h, so, t_mid = q["P"], q["h"], q["so"], q["t_mid"]
        t0 = time.perf_counter()
        dets = self.mask_detections(P, h, t_mid)
        self._tick("mask_det_ms", t0)
        t0 = time.perf_counter()
        for tr in self.tracks:
            tr.predict(t_mid)
        matched_tracks = self.associate(dets, t_mid)
        self._tick("assoc_ms", t0)
        t0 = time.perf_counter()
        gdets = self.gate_detections(P, h, q["hs"], so, t_mid, matched_tracks)
        self._tick("gate_ms", t0)
        t0 = time.perf_counter()
        self.lifecycle(t_mid, matched_tracks)
        self._tick("lifecycle_ms", t0)
        self.last_dets = dets + gdets
        return self.last_dets

    def mask_detections(self, P, h, t_mid):
        c = self.c
        out = []
        if not len(P):
            return out
        for name, L in self.masks.items():
            mt, inst, K, cls_of, frame = min(L, key=lambda m: abs(m[0] - t_mid))
            if abs(mt - t_mid) > c["mask_window_s"]:
                continue
            T_bc = self.T_base_frame(frame)
            if T_bc is None:
                continue
            T_oc = self.poses.at([mt])[0] @ T_bc
            Rco = T_oc[:3, :3].T
            pc = (P - T_oc[:3, 3]) @ Rco.T
            z = pc[:, 2]
            Hh, Ww = inst.shape
            ok = z > 0.3
            u = np.full(len(P), -1, np.int64)
            v = np.full(len(P), -1, np.int64)
            u[ok] = np.floor(K[0, 0] * pc[ok, 0] / z[ok] + K[0, 2]).astype(np.int64)
            v[ok] = np.floor(K[1, 1] * pc[ok, 1] / z[ok] + K[1, 2]).astype(np.int64)
            ok &= (u >= 0) & (u < Ww) & (v >= 0) & (v < Hh)
            if not ok.any():
                continue
            idx = np.flatnonzero(ok)
            slot = (inst[v[idx], u[idx]] & np.uint64(0xFFFF)).astype(np.int64)
            has = slot > 0
            idx, slot = idx[has], slot[has]
            if not len(idx):
                continue
            cls = cls_of[slot >> 10]
            tracked = cls >= 0
            idx, slot, cls = idx[tracked], slot[tracked], cls[tracked]
            rng = z[idx]
            order = np.lexsort((rng, slot))
            idx, slot, cls, rng = idx[order], slot[order], cls[order], rng[order]
            starts = np.flatnonzero(np.r_[True, slot[1:] != slot[:-1]])
            ends = np.r_[starts[1:], len(slot)]
            cam_o = T_oc[:3, 3]
            for s0, s1 in zip(starts, ends):
                d = self.cluster_det(P[idx[s0:s1]], h[idx[s0:s1]], rng[s0:s1], CLASS_NAMES[cls[s0]], cam_o)
                if d is not None:
                    d["src"], d["cam"] = "mask", name
                    out.append(d)
        return self.merge(out)

    def cluster_det(self, Q, hq, rng, cls, origin):
        """points of one mask instance (sorted by range) -> detection of the nearest range cluster"""
        c, cp = self.c, CLASS_PARAMS[cls]
        n = len(rng)
        if n < cp["min_pts"]:
            return None
        cut = np.flatnonzero(np.diff(rng) > c["range_gap_m"]) + 1
        bounds = np.r_[0, cut, n]
        need = max(cp["min_pts"], int(c["cluster_frac"] * n))
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a >= need:
                break
        else:
            return None
        Q, hq = Q[a:b], hq[a:b]
        xy = Q[:, :2]
        m = np.median(xy, axis=0)
        dd = np.linalg.norm(xy - m, axis=1)
        inl = dd < 0.5 * cp["max_ext"]
        if inl.sum() < cp["min_pts"]:
            return None
        xy, hq = xy[inl], hq[inl]
        return self.make_det(xy, hq, cls, origin)

    def make_det(self, xy, hq, cls, origin):
        cp = CLASS_PARAMS[cls]
        cen = xy.mean(0)
        yaw, size = np.nan, np.array(cp["size"], float)
        if cp["shape"] == "rect" and len(xy) >= 8:
            ev, evec = np.linalg.eigh(np.cov((xy - cen).T))
            l1, l2 = np.sqrt(np.maximum(ev[::-1], 1e-6)) * 3.4  # +-1.7 sigma ~ extent of a uniform box side
            if l1 > 1.4 * l2:
                yaw = math.atan2(evec[1, 1], evec[0, 1])
            size[0] = np.clip(max(l1, size[0]), size[0], cp["max_ext"])
        ray = cen - origin[:2]
        nr = np.linalg.norm(ray)
        if nr > 1e-3:
            cen = cen + ray / nr * cp["depth_off"]
        return dict(cls=cls, xy=cen, yaw=yaw, size=size, top=float(np.max(hq)), n=int(len(xy)))

    def merge(self, dets):
        c = self.c
        out = []
        for d in sorted(dets, key=lambda d: -d["n"]):
            for o in out:
                if o["cls"] == d["cls"] and np.linalg.norm(o["xy"] - d["xy"]) < c["merge_m"]:
                    w = o["n"] / (o["n"] + d["n"])
                    o["xy"] = w * o["xy"] + (1 - w) * d["xy"]
                    o["n"] += d["n"]
                    o["top"] = max(o["top"], d["top"])
                    break
            else:
                out.append(dict(d))
        return out

    def associate(self, dets, t):
        c = self.c
        matched = set()
        if dets and self.tracks:
            C = np.full((len(self.tracks), len(dets)), 1e6)
            for i, tr in enumerate(self.tracks):
                S_inv = np.linalg.inv(tr.P[:2, :2] + np.eye(2) * CLASS_PARAMS[tr.cls]["sig_z"] ** 2)
                for j, d in enumerate(dets):
                    if d["cls"] != tr.cls:
                        continue
                    y = d["xy"] - tr.x[:2]
                    if np.linalg.norm(y) > c["assoc_max_m"]:
                        continue
                    m2 = float(y @ S_inv @ y)
                    if m2 < c["assoc_chi2"]:
                        C[i, j] = m2
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] < 1e5:
                    self.update(self.tracks[i], dets[j], t, mask=True)
                    dets[j]["track"] = self.tracks[i].id
                    matched.add(self.tracks[i].id)
        for d in dets:
            if "track" not in d:
                tr = Track(self.next_id, d, t)
                self.next_id += 1
                self.tracks.append(tr)
                d["track"] = tr.id
                matched.add(tr.id)
        return matched

    def update(self, tr, d, t, mask):
        cp = CLASS_PARAMS[tr.cls]
        s = cp["sig_z"]
        if tr.hits == 1 and not tr.confirmed:  # two-point start: heading and speed from the first two detections
            dxy = np.asarray(d["xy"]) - tr.first_xy
            dt = t - tr.first_t
            dist = float(np.linalg.norm(dxy))
            if dt > 0.05 and dist > 0.15:
                tr.x[2] = math.atan2(dxy[1], dxy[0])
                tr.x[3] = min(dist / dt, cp["vmax"])
                tr.P[2, 2], tr.P[3, 3] = 0.4 ** 2, 0.8 ** 2
                tr.P[2, :2] = tr.P[:2, 2] = tr.P[3, :2] = tr.P[:2, 3] = tr.P[2, 3] = tr.P[3, 2] = 0.0
        if np.isfinite(d["yaw"]):
            zy = d["yaw"] if abs(wrap(d["yaw"] - tr.x[2])) < np.pi / 2 else wrap(d["yaw"] + np.pi)
            ekf_update(tr, np.array([d["xy"][0], d["xy"][1], zy]), np.diag([s * s, s * s, 0.3 ** 2]), H_POSYAW)
        else:
            ekf_update(tr, np.asarray(d["xy"], float), np.diag([s * s, s * s]), H_POS)
        tr.hits += 1
        tr.n_updates += 1
        tr.misses = 0
        tr.t_update = t
        if mask:
            tr.t_mask = t
        tr.size = 0.8 * tr.size + 0.2 * np.asarray(d["size"], float)
        tr.top = 0.8 * tr.top + 0.2 * d["top"]
        if tr.hits >= self.c["confirm_hits"]:
            tr.confirmed = True

    def gate_detections(self, P, h, hs, so, t, matched):
        c = self.c
        out = []
        if not len(P):
            return out
        for tr in self.tracks:
            if not tr.confirmed or tr.id in matched or t - tr.t_mask > c["gate_only_max_s"]:
                continue
            cp = CLASS_PARAMS[tr.cls]
            rad = 0.5 * float(np.hypot(*tr.size[:2])) if cp["shape"] == "rect" else 0.5 * tr.size[0]
            g = rad + c["gate_margin_m"] + min(2 * tr.pos_sigma(), 1.0)
            d2 = np.sum((P[:, :2] - tr.x[:2]) ** 2, axis=1)
            # points the static map explains (at or below its surface) are clutter, not the agent: the mapper ray-clears
            # an agent out of the elevation within seconds, while walls, poles and hedges stay
            sel = (d2 < g * g) & (h < tr.top + 0.4) & (h > hs + c["static_margin_m"])
            if sel.sum() < c["gate_min_pts"]:
                continue
            xy, hq = P[sel, :2], h[sel]
            if np.linalg.norm(xy.max(0) - xy.min(0)) > cp["max_ext"]:  # a wall or a hedge in the gate, not the agent
                continue
            d = self.make_det(xy, hq, tr.cls, so)
            y = d["xy"] - tr.x[:2]
            if float(y @ np.linalg.inv(tr.P[:2, :2] + np.eye(2) * cp["sig_z"] ** 2) @ y) > c["assoc_chi2"]:
                continue
            d["src"], d["cam"], d["track"] = "gate", "", tr.id
            self.update(tr, d, t, mask=False)
            matched.add(tr.id)
            out.append(d)
        return out

    def lifecycle(self, t, matched):
        c = self.c
        keep = []
        for tr in self.tracks:
            if tr.id not in matched:
                tr.misses += 1
            if not tr.confirmed and tr.misses >= c["tentative_max_miss"]:
                continue
            if tr.confirmed and (t - tr.t_update > c["max_coast_s"] or tr.pos_sigma() > c["max_sigma_m"]):
                continue
            keep.append(tr)
        # duplicates: two confirmed tracks of one class on top of each other -> keep the older
        keep.sort(key=lambda tr: tr.id)
        out = []
        for tr in keep:
            if tr.confirmed and any(o.confirmed and o.cls == tr.cls and np.linalg.norm(o.x[:2] - tr.x[:2]) < 0.4 for o in out):
                continue
            out.append(tr)
        self.tracks = out

    # ---- outputs
    def track_arrays(self, t=None, confirmed_only=False):
        """-> dict of arrays (predicted to t when given)"""
        rows = []
        for tr in self.tracks:
            if confirmed_only and not tr.confirmed:
                continue
            x, P = (ctrv_predict(tr.x, tr.P, t - tr.t, tr.cls) if t is not None and t > tr.t else (tr.x, tr.P))
            rows.append((tr.id, CLASS_NAMES.index(tr.cls), tr.confirmed, x, float(np.sqrt(max(P[0, 0], P[1, 1]))), tr.size, tr.top,
                         tr.t_update, tr.t_mask))
        n = len(rows)
        gz = self.ground_at(np.array([r[3][:2] for r in rows]).reshape(-1, 2)) if n and self.ground is not None else np.zeros(n)
        return dict(id=np.array([r[0] for r in rows], np.int32), cls=np.array([r[1] for r in rows], np.int8),
                    confirmed=np.array([r[2] for r in rows], np.uint8), state=np.array([r[3] for r in rows], np.float32).reshape(n, 5),
                    pos_sigma=np.array([r[4] for r in rows], np.float32), size=np.array([r[5] for r in rows], np.float32).reshape(n, 3),
                    z=np.nan_to_num(gz).astype(np.float32), height=np.array([r[6] for r in rows], np.float32),
                    last_update=np.array([r[7] for r in rows], np.float64), last_mask=np.array([r[8] for r in rows], np.float64))

    def dynamic_layer(self, t, origin, res, W, H):
        """u8 [H, W] on the local-map grid: 255 footprint at t, lower = predicted footprint over the horizon"""
        c = self.c
        t0 = time.perf_counter()
        occ = np.zeros((H, W), np.uint8)
        ox, oy = float(origin[0]), float(origin[1])
        steps = np.arange(0.0, c["horizon_s"] + 1e-6, c["horizon_step_s"])
        for tr in self.tracks:
            if not tr.confirmed:
                continue
            cp = CLASS_PARAMS[tr.cls]
            x, P = tr.x, tr.P
            tp = tr.t
            for k, tau in enumerate(steps):
                tt = t + tau
                if tt > tp:
                    x, P = ctrv_predict(x, P, tt - tp, tr.cls)
                    tp = tt
                infl = min(2 * float(np.sqrt(max(P[0, 0], P[1, 1]))), c["max_inflate_m"])
                val = 255 if k == 0 else int(200 * (1 - k / len(steps)))
                L, Wd = tr.size[0] / 2 + infl, tr.size[1] / 2 + infl
                rr = max(L, Wd)
                i0, i1 = int((x[0] - rr - ox) / res), int((x[0] + rr - ox) / res) + 1
                j0, j1 = int((x[1] - rr - oy) / res), int((x[1] + rr - oy) / res) + 1
                i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, W), min(j1, H)
                if i0 >= i1 or j0 >= j1:
                    continue
                X = ox + (np.arange(i0, i1) + 0.5) * res - x[0]
                Y = oy + (np.arange(j0, j1) + 0.5) * res - x[1]
                X, Y = np.meshgrid(X, Y)
                if cp["shape"] == "disk":
                    inside = X * X + Y * Y <= L * L
                else:
                    cy_, sy_ = math.cos(x[2]), math.sin(x[2])
                    inside = (np.abs(cy_ * X + sy_ * Y) <= L) & (np.abs(-sy_ * X + cy_ * Y) <= Wd)
                win = occ[j0:j1, i0:i1]
                np.maximum(win, np.where(inside, np.uint8(val), np.uint8(0)), out=win)
        self._tick("raster_ms", t0)
        return occ
