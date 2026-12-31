// C++ port of dora/dyn_track.py (see include/hound_mapping/dyn_tracker.hpp).
#include "hound_mapping/dyn_tracker.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

namespace hound_mapping {
namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

const char* kNames[kDynClasses] = {"person", "bicycle", "car", "truck"};

double wrap(double a) {
  a = std::fmod(a + M_PI, 2 * M_PI);
  if (a < 0) a += 2 * M_PI;
  return a - M_PI;
}

/// 1D sliding minimum (van Herk / Gil-Werman), window k (odd), centred; NaN counts as +inf.
void slidingMin(const float* in, float* out, int n, int stride, int k, std::vector<float>& g, std::vector<float>& h) {
  const int r = k / 2;
  const int m = n + 2 * r;
  const int nb = (m + k - 1) / k;
  g.assign(static_cast<size_t>(nb * k), std::numeric_limits<float>::infinity());
  h.assign(g.size(), std::numeric_limits<float>::infinity());
  auto val = [&](int i) {  // padded index -> value
    const int j = i - r;
    if (j < 0 || j >= n) return std::numeric_limits<float>::infinity();
    const float v = in[static_cast<size_t>(j) * stride];
    return std::isnan(v) ? std::numeric_limits<float>::infinity() : v;
  };
  for (int b = 0; b < nb; ++b) {
    const int s = b * k;
    g[s] = val(s);
    for (int i = 1; i < k; ++i) g[s + i] = std::min(g[s + i - 1], val(s + i));
    h[s + k - 1] = val(s + k - 1);
    for (int i = k - 2; i >= 0; --i) h[s + i] = std::min(h[s + i + 1], val(s + i));
  }
  for (int j = 0; j < n; ++j) out[static_cast<size_t>(j) * stride] = std::min(h[j], g[j + k - 1]);  // window [j, j+k-1] padded
}

/// Rectangular assignment (rows <= cols after transpose), minimum cost; cost >= big = forbidden. Returns row -> col (-1).
std::vector<int> hungarian(const std::vector<std::vector<double>>& C, double big) {
  const int n0 = static_cast<int>(C.size());
  if (n0 == 0) return {};
  const int m0 = static_cast<int>(C[0].size());
  const bool tr = n0 > m0;
  const int n = tr ? m0 : n0, m = tr ? n0 : m0;
  auto cost = [&](int i, int j) { return tr ? C[j][i] : C[i][j]; };
  const double INF = std::numeric_limits<double>::infinity();
  std::vector<double> u(n + 1, 0), v(m + 1, 0), minv(m + 1);
  std::vector<int> p(m + 1, 0), way(m + 1, 0);
  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::fill(minv.begin(), minv.end(), INF);
    std::vector<char> used(m + 1, 0);
    do {
      used[j0] = 1;
      const int i0 = p[j0];
      double delta = INF;
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (used[j]) continue;
        const double cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) minv[j] = cur, way[j] = j0;
        if (minv[j] < delta) delta = minv[j], j1 = j;
      }
      for (int j = 0; j <= m; ++j) {
        if (used[j]) u[p[j]] += delta, v[j] -= delta;
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0);
  }
  std::vector<int> out(n0, -1);
  for (int j = 1; j <= m; ++j) {
    if (p[j] == 0) continue;
    const int i = p[j] - 1, jj = j - 1;
    const int r = tr ? jj : i, c = tr ? i : jj;
    if (C[r][c] < big) out[r] = c;
  }
  return out;
}

bool contains(const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

}  // namespace

const char* dynClassName(int c) { return c >= 0 && c < kDynClasses ? kNames[c] : "?"; }
int dynClassIndex(const std::string& p) {
  for (int c = 0; c < kDynClasses; ++c)
    if (p == kNames[c]) return c;
  return -1;
}

DynConfig::DynConfig() {
  //          disk  len   wid   hgt  depth  sig_a sig_wd sig_z min  max_ext vmax  wmax
  cls[0] = {true, 0.50f, 0.50f, 1.8f, 0.18f, 2.0f, 3.0f, 0.15f, 4, 1.2f, 3.0f, 2.0f};    // person
  cls[1] = {false, 1.8f, 0.6f, 1.2f, 0.15f, 2.5f, 1.5f, 0.2f, 4, 2.5f, 8.0f, 1.5f};     // bicycle
  cls[2] = {false, 0.8f, 0.46f, 0.3f, 0.15f, 3.0f, 1.5f, 0.2f, 4, 5.5f, 10.0f, 1.5f};   // car (1/5 scale nominal)
  cls[3] = {false, 6.0f, 2.5f, 3.0f, 0.8f, 2.0f, 0.8f, 0.3f, 6, 12.0f, 15.0f, 0.8f};    // truck
}

double DynTrack::posSigma() const { return std::sqrt(std::max(P(0, 0), P(1, 1))); }

DynTracker::DynTracker(const DynConfig& c) : c_(c) {}

// ------------------------------------------------------------------ inputs
bool DynTracker::setGround(double stamp_s, double ox, double oy, float res, int W, int H, const float* e) {
  if (!groundDue(stamp_s)) return false;
  const int k = std::max(1, static_cast<int>(std::lround(c_.ground_window_m / res))) | 1;
  elev_.assign(e, e + static_cast<size_t>(W) * H);
  std::vector<float> tmp(elev_.size());
  ground_.resize(elev_.size());
  std::vector<float> g, h;
  for (int y = 0; y < H; ++y) slidingMin(&elev_[static_cast<size_t>(y) * W], &tmp[static_cast<size_t>(y) * W], W, 1, k, g, h);
  for (int x = 0; x < W; ++x) slidingMin(&tmp[x], &ground_[x], H, W, k, g, h);
  gox_ = ox, goy_ = oy, gres_ = res, gW_ = W, gH_ = H, ground_t_ = stamp_s;
  return true;
}

float DynTracker::gridAt(const std::vector<float>& g, double x, double y) const {
  const int ix = static_cast<int>(std::floor((x - gox_) / gres_)), iy = static_cast<int>(std::floor((y - goy_) / gres_));
  if (ix < 0 || ix >= gW_ || iy < 0 || iy >= gH_) return std::numeric_limits<float>::quiet_NaN();
  return g[static_cast<size_t>(iy) * gW_ + ix];
}

float DynTracker::groundAt(double x, double y) const {
  return ground_.empty() ? std::numeric_limits<float>::quiet_NaN() : gridAt(ground_, x, y);
}

void DynTracker::addMask(DynMask&& m) {
  auto& L = masks_[m.camera];
  L.push_back(std::move(m));
  while (static_cast<int>(L.size()) > c_.mask_keep) L.pop_front();
}

void DynTracker::addScan(int64_t stamp_ns, const std::vector<Eigen::Vector3f>& P, const Eigen::Vector3d& so,
                         double transform_ms, int n_points) {
  const double ts = static_cast<double>(stamp_ns) * 1e-9;
  now_ = std::max(now_, ts);
  if (ground_.empty()) return;
  const auto t0 = Clock::now();
  Scan s;
  s.stamp_ns = stamp_ns;
  s.t_mid = ts - 0.05;  // the stamp is the scan's end; an object was seen 0.05 s before it on average
  s.so = so;
  s.P.reserve(P.size() / 3);
  for (const auto& p : P) {
    const float gz = gridAt(ground_, p.x(), p.y());
    if (std::isnan(gz)) continue;
    const float hh = p.z() - gz;
    if (!(hh > c_.ground_clear_m && hh < c_.max_height_m)) continue;
    s.P.push_back(p);
    s.h.push_back(hh);
    s.hs.push_back(gridAt(elev_, p.x(), p.y()) - gz);
  }
  s.tim.transform_ms = transform_ms;
  s.tim.ground_ms = msSince(t0);
  s.tim.n_points = n_points;
  s.tim.n_candidates = static_cast<int>(s.P.size());
  queue_.push_back(std::move(s));
}

bool DynTracker::ready(const Scan& s) const {
  if (now_ - s.t_mid > c_.max_wait_s) return true;
  for (const auto& kv : masks_)
    if (kv.second.empty() || kv.second.back().stamp < s.t_mid - c_.mask_window_s) return false;
  return true;
}

std::vector<DynTracker::Result> DynTracker::drain(double now_s) {
  now_ = std::max(now_, now_s);
  std::vector<Result> out;
  while (!queue_.empty() && ready(queue_.front())) {
    Scan s = std::move(queue_.front());
    queue_.pop_front();
    Result r;
    r.stamp_ns = s.stamp_ns;
    r.dets = process(s);
    r.tim = s.tim;
    r.tim.n_dets = static_cast<int>(r.dets.size());
    out.push_back(std::move(r));
  }
  return out;
}

// ------------------------------------------------------------------ per scan
std::vector<DynDetection> DynTracker::process(Scan& s) {
  const auto t_all = Clock::now();
  auto t0 = Clock::now();
  std::vector<DynDetection> dets = maskDetections(s);
  s.tim.mask_ms = msSince(t0);
  t0 = Clock::now();
  for (auto& tr : tracks_)
    if (s.t_mid > tr.t) {
      predict(c_.cls[tr.cls], tr.x, tr.P, s.t_mid - tr.t, &tr.x, &tr.P);
      tr.t = s.t_mid;
    }
  std::vector<int> matched;
  associate(dets, s.t_mid, &matched);
  s.tim.assoc_ms = msSince(t0);
  t0 = Clock::now();
  gateDetections(s, s.t_mid, &matched, &dets);
  s.tim.gate_ms = msSince(t0);
  lifecycle(s.t_mid, matched);
  s.tim.process_ms = msSince(t_all);
  return dets;
}

std::vector<DynDetection> DynTracker::maskDetections(const Scan& s) {
  std::vector<DynDetection> out;
  if (s.P.empty()) return out;
  struct Hit {
    int slot;
    float rng;
    int idx;
  };
  std::vector<Hit> hits;
  for (const auto& kv : masks_) {
    const DynMask* best = nullptr;
    for (const auto& m : kv.second)
      if (!best || std::abs(m.stamp - s.t_mid) < std::abs(best->stamp - s.t_mid)) best = &m;
    if (!best || std::abs(best->stamp - s.t_mid) > c_.mask_window_s) continue;
    const DynMask& m = *best;
    const Eigen::Matrix3f Rco = m.T_odom_cam.linear().transpose().cast<float>();
    const Eigen::Vector3f to = m.T_odom_cam.translation().cast<float>();
    const float fx = m.K(0, 0), fy = m.K(1, 1), cx = m.K(0, 2), cy = m.K(1, 2);
    hits.clear();
    for (int i = 0; i < static_cast<int>(s.P.size()); ++i) {
      const Eigen::Vector3f pc = Rco * (s.P[i] - to);
      if (pc.z() <= 0.3f) continue;
      const int u = static_cast<int>(std::floor(fx * pc.x() / pc.z() + cx));
      const int v = static_cast<int>(std::floor(fy * pc.y() / pc.z() + cy));
      if (u < 0 || u >= m.W || v < 0 || v >= m.H) continue;
      const int slot = static_cast<int>(m.inst[static_cast<size_t>(v) * m.W + u] & 0xFFFFu);
      if (slot == 0 || m.cls_of_prompt[(slot >> 10) & 63] < 0) continue;
      hits.push_back({slot, pc.z(), i});
    }
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.slot != b.slot ? a.slot < b.slot : a.rng < b.rng; });
    const Eigen::Vector3d cam_o = m.T_odom_cam.translation();
    std::vector<int> idx;
    std::vector<float> rng;
    for (size_t a = 0; a < hits.size();) {
      size_t b = a;
      idx.clear(), rng.clear();
      while (b < hits.size() && hits[b].slot == hits[a].slot) idx.push_back(hits[b].idx), rng.push_back(hits[b].rng), ++b;
      DynDetection d;
      if (clusterDet(idx, rng, s, m.cls_of_prompt[(hits[a].slot >> 10) & 63], cam_o, &d)) out.push_back(d);
      a = b;
    }
  }
  // merge detections of one agent seen by two cameras
  std::sort(out.begin(), out.end(), [](const DynDetection& a, const DynDetection& b) { return a.n > b.n; });
  std::vector<DynDetection> merged;
  for (const auto& d : out) {
    bool done = false;
    for (auto& o : merged)
      if (o.cls == d.cls && (o.xy - d.xy).norm() < c_.merge_m) {
        const double w = static_cast<double>(o.n) / (o.n + d.n);
        o.xy = w * o.xy + (1 - w) * d.xy;
        o.n += d.n;
        o.top = std::max(o.top, d.top);
        done = true;
        break;
      }
    if (!done) merged.push_back(d);
  }
  return merged;
}

bool DynTracker::clusterDet(std::vector<int>& idx, const std::vector<float>& rng, const Scan& s, int cls,
                            const Eigen::Vector3d& origin, DynDetection* d) const {
  const DynClassParams& cp = c_.cls[cls];
  const int n = static_cast<int>(rng.size());
  if (n < cp.min_pts) return false;
  const int need = std::max(cp.min_pts, static_cast<int>(c_.cluster_frac * n));
  int a = 0, b = -1;
  for (int i = 0; i < n; ++i) {  // nearest range cluster with enough points
    if (i == n - 1 || rng[i + 1] - rng[i] > c_.range_gap_m) {
      if (i + 1 - a >= need) {
        b = i + 1;
        break;
      }
      a = i + 1;
    }
  }
  if (b < 0) return false;
  std::vector<double> xs, ys;
  for (int i = a; i < b; ++i) xs.push_back(s.P[idx[i]].x()), ys.push_back(s.P[idx[i]].y());
  auto median = [](std::vector<double> v) {
    const size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    double hi = v[m];
    if (v.size() % 2) return hi;
    return 0.5 * (hi + *std::max_element(v.begin(), v.begin() + m));
  };
  const double mx = median(xs), my = median(ys);
  std::vector<Eigen::Vector2d> xy;
  float top = -1e9f;
  for (int i = a; i < b; ++i) {
    const auto& p = s.P[idx[i]];
    if (std::hypot(p.x() - mx, p.y() - my) < 0.5 * cp.max_ext) {
      xy.emplace_back(p.x(), p.y());
      top = std::max(top, s.h[idx[i]]);
    }
  }
  if (static_cast<int>(xy.size()) < cp.min_pts) return false;
  *d = makeDet(xy, top, cls, origin);
  return true;
}

DynDetection DynTracker::makeDet(const std::vector<Eigen::Vector2d>& xy, float top, int cls, const Eigen::Vector3d& origin) const {
  const DynClassParams& cp = c_.cls[cls];
  DynDetection d;
  d.cls = cls;
  d.top = top;
  d.n = static_cast<int>(xy.size());
  d.size = Eigen::Vector3f(cp.len, cp.wid, cp.hgt);
  Eigen::Vector2d cen = Eigen::Vector2d::Zero();
  for (const auto& p : xy) cen += p;
  cen /= static_cast<double>(xy.size());
  if (!cp.disk && xy.size() >= 8) {
    Eigen::Matrix2d C = Eigen::Matrix2d::Zero();
    for (const auto& p : xy) C += (p - cen) * (p - cen).transpose();
    C /= static_cast<double>(xy.size() - 1);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(C);  // ascending
    const double l1 = std::sqrt(std::max(es.eigenvalues()(1), 1e-6)) * 3.4, l2 = std::sqrt(std::max(es.eigenvalues()(0), 1e-6)) * 3.4;
    if (l1 > 1.4 * l2) {
      d.yaw = std::atan2(es.eigenvectors()(1, 1), es.eigenvectors()(0, 1));
      d.has_yaw = true;
    }
    d.size.x() = static_cast<float>(std::clamp(std::max(l1, static_cast<double>(cp.len)), static_cast<double>(cp.len),
                                               static_cast<double>(cp.max_ext)));
  }
  const Eigen::Vector2d ray = cen - origin.head<2>();
  if (ray.norm() > 1e-3) cen += ray.normalized() * cp.depth_off;
  d.xy = cen;
  return d;
}

// ------------------------------------------------------------------ EKF (CTRV)
void DynTracker::predict(const DynClassParams& cp, const Vec5& x, const Mat5& P, double dt, Vec5* xo, Mat5* Po) {
  const double px = x(0), py = x(1), th = x(2), v = x(3), w = x(4);
  const double s0 = std::sin(th), c0 = std::cos(th);
  Mat5 F = Mat5::Identity();
  Vec5 xn;
  if (std::abs(w) > 1e-3) {
    const double th1 = th + w * dt, s1 = std::sin(th1), c1 = std::cos(th1);
    xn << px + v / w * (s1 - s0), py + v / w * (c0 - c1), th1, v, w;
    F(0, 2) = v / w * (c1 - c0), F(0, 3) = (s1 - s0) / w, F(0, 4) = v / (w * w) * (s0 - s1) + v * dt * c1 / w;
    F(1, 2) = v / w * (s1 - s0), F(1, 3) = (c0 - c1) / w, F(1, 4) = v / (w * w) * (c1 - c0) + v * dt * s1 / w;
  } else {
    xn << px + v * c0 * dt, py + v * s0 * dt, th + w * dt, v, w;
    F(0, 2) = -v * s0 * dt, F(0, 3) = c0 * dt, F(0, 4) = -0.5 * v * s0 * dt * dt;
    F(1, 2) = v * c0 * dt, F(1, 3) = s0 * dt, F(1, 4) = 0.5 * v * c0 * dt * dt;
  }
  F(2, 4) = dt;
  Eigen::Matrix<double, 5, 2> G;
  G << 0.5 * dt * dt * c0, 0, 0.5 * dt * dt * s0, 0, 0, 0.5 * dt * dt, dt, 0, 0, dt;
  const Eigen::Vector2d q(cp.sig_a * cp.sig_a, cp.sig_wd * cp.sig_wd);
  Mat5 Q = G * q.asDiagonal() * G.transpose();
  Q.diagonal().head<3>().array() += 1e-4 * dt;
  xn(2) = wrap(xn(2));
  xn(3) = std::clamp(xn(3), -static_cast<double>(cp.vmax), static_cast<double>(cp.vmax));
  xn(4) = std::clamp(xn(4), -static_cast<double>(cp.wmax), static_cast<double>(cp.wmax));
  *Po = F * P * F.transpose() + Q;
  *xo = xn;
}

namespace {
template <int M>
void ekfUpdate(DynTrack& tr, const DynClassParams& cp, const Eigen::Matrix<double, M, 1>& z, const Eigen::Matrix<double, M, M>& R) {
  Eigen::Matrix<double, M, 5> H = Eigen::Matrix<double, M, 5>::Zero();
  for (int i = 0; i < M; ++i) H(i, i) = 1.0;
  Eigen::Matrix<double, M, 1> y = z - H * tr.x;
  if (M == 3) y(M - 1) = wrap(y(M - 1));
  const Eigen::Matrix<double, M, M> S = H * tr.P * H.transpose() + R;
  const Eigen::Matrix<double, 5, M> K = tr.P * H.transpose() * S.inverse();
  tr.x += K * y;
  tr.x(2) = wrap(tr.x(2));
  tr.x(4) = std::clamp(tr.x(4), -static_cast<double>(cp.wmax), static_cast<double>(cp.wmax));
  tr.P = (Mat5::Identity() - K * H) * tr.P;
  tr.P = 0.5 * (tr.P + tr.P.transpose()).eval();
  if (tr.x(3) < -0.2) {  // moving backwards along yaw = forwards along yaw + pi
    tr.x(2) = wrap(tr.x(2) + M_PI);
    tr.x(3) = -tr.x(3);
    Mat5 J = Mat5::Identity();
    J(3, 3) = -1;
    tr.P = J * tr.P * J;
  }
}
}  // namespace

void DynTracker::associate(std::vector<DynDetection>& dets, double t, std::vector<int>* matched) {
  const double big = 1e6;
  if (!dets.empty() && !tracks_.empty()) {
    std::vector<std::vector<double>> C(tracks_.size(), std::vector<double>(dets.size(), big));
    for (size_t i = 0; i < tracks_.size(); ++i) {
      const auto& tr = tracks_[i];
      const double sz = c_.cls[tr.cls].sig_z;
      const Eigen::Matrix2d Si = (tr.P.topLeftCorner<2, 2>() + Eigen::Matrix2d::Identity() * sz * sz).inverse();
      for (size_t j = 0; j < dets.size(); ++j) {
        if (dets[j].cls != tr.cls) continue;
        const Eigen::Vector2d y = dets[j].xy - tr.x.head<2>();
        if (y.norm() > c_.assoc_max_m) continue;
        const double m2 = y.dot(Si * y);
        if (m2 < c_.assoc_chi2) C[i][j] = m2;
      }
    }
    const std::vector<int> a = hungarian(C, big);
    for (size_t i = 0; i < a.size(); ++i)
      if (a[i] >= 0) {
        update(tracks_[i], dets[a[i]], t, true);
        dets[a[i]].track = tracks_[i].id;
        matched->push_back(tracks_[i].id);
      }
  }
  for (auto& d : dets) {
    if (d.track >= 0) continue;
    const DynClassParams& cp = c_.cls[d.cls];
    DynTrack tr;
    tr.id = next_id_++;
    tr.cls = d.cls;
    tr.t = tr.t_update = tr.t_mask = tr.first_t = t;
    tr.x << d.xy.x(), d.xy.y(), d.has_yaw ? d.yaw : 0.0, 0.0, 0.0;
    const double s = cp.sig_z, sy = d.has_yaw ? 0.5 : M_PI;
    Vec5 p0;
    p0 << s * s, s * s, sy * sy, 1.5 * 1.5, 0.5 * 0.5;
    tr.P = p0.asDiagonal();
    tr.hits = 1;
    tr.first_xy = d.xy;
    tr.size = d.size;
    tr.top = d.top;
    d.track = tr.id;
    matched->push_back(tr.id);
    tracks_.push_back(tr);
  }
}

void DynTracker::update(DynTrack& tr, const DynDetection& d, double t, bool mask) {
  const DynClassParams& cp = c_.cls[tr.cls];
  const double s = cp.sig_z;
  if (tr.hits == 1 && !tr.confirmed) {  // two-point start: heading and speed from the first two detections
    const Eigen::Vector2d dxy = d.xy - tr.first_xy;
    const double dt = t - tr.first_t, dist = dxy.norm();
    if (dt > 0.05 && dist > 0.15) {
      tr.x(2) = std::atan2(dxy.y(), dxy.x());
      tr.x(3) = std::min(dist / dt, static_cast<double>(cp.vmax));
      for (int k = 2; k <= 3; ++k)
        for (int j = 0; j < 4; ++j)
          if (j != k) tr.P(k, j) = tr.P(j, k) = 0.0;
      tr.P(2, 2) = 0.4 * 0.4, tr.P(3, 3) = 0.8 * 0.8;
    }
  }
  if (d.has_yaw) {
    const double zy = std::abs(wrap(d.yaw - tr.x(2))) < M_PI / 2 ? d.yaw : wrap(d.yaw + M_PI);
    ekfUpdate<3>(tr, cp, Eigen::Vector3d(d.xy.x(), d.xy.y(), zy), Eigen::Vector3d(s * s, s * s, 0.09).asDiagonal());
  } else {
    ekfUpdate<2>(tr, cp, d.xy, Eigen::Vector2d(s * s, s * s).asDiagonal());
  }
  tr.hits += 1;
  tr.misses = 0;
  tr.t_update = t;
  if (mask) tr.t_mask = t;
  tr.size = 0.8f * tr.size + 0.2f * d.size;
  tr.top = 0.8f * tr.top + 0.2f * d.top;
  if (tr.hits >= c_.confirm_hits) tr.confirmed = true;
}

void DynTracker::gateDetections(const Scan& s, double t, std::vector<int>* matched, std::vector<DynDetection>* out) {
  if (s.P.empty()) return;
  std::vector<Eigen::Vector2d> xy;
  for (auto& tr : tracks_) {
    if (!tr.confirmed || contains(*matched, tr.id) || t - tr.t_mask > c_.gate_only_max_s) continue;
    const DynClassParams& cp = c_.cls[tr.cls];
    const double rad = cp.disk ? 0.5 * tr.size.x() : 0.5 * std::hypot(tr.size.x(), tr.size.y());
    const double g = rad + c_.gate_margin_m + std::min(2 * tr.posSigma(), 1.0);
    xy.clear();
    float top = -1e9f;
    Eigen::Vector2d lo(1e9, 1e9), hi(-1e9, -1e9);
    for (size_t i = 0; i < s.P.size(); ++i) {
      const double dx = s.P[i].x() - tr.x(0), dy = s.P[i].y() - tr.x(1);
      // points the static map explains (at or below its surface) are clutter: the mapper ray-clears an agent out of
      // the elevation within seconds, while walls, poles and hedges stay
      if (dx * dx + dy * dy >= g * g || s.h[i] >= tr.top + 0.4f || !(s.h[i] > s.hs[i] + c_.static_margin_m)) continue;
      xy.emplace_back(s.P[i].x(), s.P[i].y());
      lo = lo.cwiseMin(xy.back()), hi = hi.cwiseMax(xy.back());
      top = std::max(top, s.h[i]);
    }
    if (static_cast<int>(xy.size()) < c_.gate_min_pts || (hi - lo).norm() > cp.max_ext) continue;
    DynDetection d = makeDet(xy, top, tr.cls, s.so);
    const Eigen::Vector2d y = d.xy - tr.x.head<2>();
    const Eigen::Matrix2d S = tr.P.topLeftCorner<2, 2>() + Eigen::Matrix2d::Identity() * cp.sig_z * cp.sig_z;
    if (y.dot(S.inverse() * y) > c_.assoc_chi2) continue;
    d.gate = true;
    d.track = tr.id;
    update(tr, d, t, false);
    matched->push_back(tr.id);
    out->push_back(d);
  }
}

void DynTracker::lifecycle(double t, const std::vector<int>& matched) {
  std::vector<DynTrack> keep;
  for (auto& tr : tracks_) {
    if (!contains(matched, tr.id)) tr.misses += 1;
    if (!tr.confirmed && tr.misses >= c_.tentative_max_miss) continue;
    if (tr.confirmed && (t - tr.t_update > c_.max_coast_s || tr.posSigma() > c_.max_sigma_m)) continue;
    keep.push_back(tr);
  }
  std::sort(keep.begin(), keep.end(), [](const DynTrack& a, const DynTrack& b) { return a.id < b.id; });
  tracks_.clear();
  for (const auto& tr : keep) {  // duplicates: two confirmed tracks of one class on top of each other -> keep the older
    bool dup = false;
    if (tr.confirmed)
      for (const auto& o : tracks_)
        if (o.confirmed && o.cls == tr.cls && (o.x.head<2>() - tr.x.head<2>()).norm() < 0.4) dup = true;
    if (!dup) tracks_.push_back(tr);
  }
}

// ------------------------------------------------------------------ dynamic layer
void DynTracker::rasterize(const DynConfig& c, const std::vector<DynTrack>& tracks, double t, double ox, double oy, float res,
                           int W, int H, uint8_t* occ) {
  std::fill(occ, occ + static_cast<size_t>(W) * H, 0);
  const int K = static_cast<int>(std::floor(c.horizon_s / c.horizon_step_s + 1e-6)) + 1;
  for (const auto& tr : tracks) {
    if (!tr.confirmed) continue;
    const DynClassParams& cp = c.cls[tr.cls];
    Vec5 x = tr.x;
    Mat5 P = tr.P;
    double tp = tr.t;
    for (int k = 0; k < K; ++k) {
      const double tt = t + k * c.horizon_step_s;
      if (tt > tp) {
        predict(cp, x, P, tt - tp, &x, &P);
        tp = tt;
      }
      const double infl = std::min(2 * std::sqrt(std::max(P(0, 0), P(1, 1))), static_cast<double>(c.max_inflate_m));
      const uint8_t val = k == 0 ? 255 : static_cast<uint8_t>(200.0 * (1.0 - static_cast<double>(k) / K));
      const double L = tr.size.x() / 2 + infl, Wd = tr.size.y() / 2 + infl, rr = std::max(L, Wd);
      const int i0 = std::max(static_cast<int>((x(0) - rr - ox) / res), 0), i1 = std::min(static_cast<int>((x(0) + rr - ox) / res) + 1, W);
      const int j0 = std::max(static_cast<int>((x(1) - rr - oy) / res), 0), j1 = std::min(static_cast<int>((x(1) + rr - oy) / res) + 1, H);
      const double cy = std::cos(x(2)), sy = std::sin(x(2));
      for (int j = j0; j < j1; ++j) {
        const double Y = oy + (j + 0.5) * res - x(1);
        for (int i = i0; i < i1; ++i) {
          const double X = ox + (i + 0.5) * res - x(0);
          const bool in = cp.disk ? X * X + Y * Y <= L * L : (std::abs(cy * X + sy * Y) <= L && std::abs(-sy * X + cy * Y) <= Wd);
          uint8_t& o = occ[static_cast<size_t>(j) * W + i];
          if (in && val > o) o = val;
        }
      }
    }
  }
}

}  // namespace hound_mapping
