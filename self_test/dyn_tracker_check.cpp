// Synthetic check of DynTracker (no ROS, no CUDA): flat ground, one camera looking along +x from the origin; a person
// walks an arc (1.3 m/s, turning 0.2 rad/s) and a 1/5 car drives a straight line; lidar points on their surfaces at
// 10 Hz, an instance word that covers their projections at 10 Hz, 0.07 s late. Checks: both tracked and confirmed,
// position error, speed, one track each, the min-filter ground and the dynamic layer.
//   g++ -O2 -std=c++17 -I include -I /usr/include/eigen3 self_test/dyn_tracker_check.cpp src/dyn_tracker.cpp -o /tmp/dyn_check
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "hound_mapping/dyn_tracker.hpp"

using namespace hound_mapping;

int main() {
  DynTracker trk;
  const int W = 600, H = 600;
  const float res = 0.05f;
  const double ox = -15, oy = -15;
  std::vector<float> elev(W * H, 0.f);
  for (int j = 290; j < 300; ++j)  // a 1 m tall block: must not lift the min-filtered ground under it
    for (int i = 500; i < 510; ++i) elev[j * W + i] = 1.0f;
  trk.setGround(0.0, ox, oy, res, W, H, elev.data());
  int fails = 0;
  auto check = [&](bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    fails += !ok;
  };
  check(trk.groundAt(ox + 505 * res, oy + 295 * res) == 0.f, "ground: min filter removes a 0.5 m block");

  Eigen::Isometry3d T_odom_cam = Eigen::Isometry3d::Identity();  // optical: z forward = +x, x right = -y, y down = -z
  T_odom_cam.linear() << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  T_odom_cam.translation() << 0, 0, 0.5;
  Eigen::Matrix3d K;
  K << 80, 0, 80, 0, 80, 45, 0, 0, 1;
  std::mt19937 rng(1);
  std::normal_distribution<double> nz(0, 0.02);

  auto person = [](double t) {  // arc in the camera's view: from (6, -2.5) heading -0.3 rad, turning left at 0.2 rad/s
    const double r = 1.3 / 0.2, a0 = -0.3, a = a0 + 0.2 * t;
    return Eigen::Vector3d(6 + r * (std::sin(a) - std::sin(a0)), -2.5 + r * (std::cos(a0) - std::cos(a)), a);
  };
  auto car = [](double t) { return Eigen::Vector3d(9 - 0.0 * t, -4 + 2.0 * t, M_PI / 2); };
  const double dt = 0.1;
  int n_scans = 0;
  double err_p = 0, err_c = 0, max_dt = 0;
  int n_err = 0;
  for (int s = 0; s < 40; ++s) {
    const double t = s * dt;
    // mask frame at t, arriving 0.07 s later: added before the scan at t + 0.1 is
    DynMask m;
    m.camera = "cam";
    m.stamp = t;
    m.H = 90, m.W = 160;
    m.inst.assign(90 * 160, 0);
    m.K = K;
    m.T_odom_cam = T_odom_cam;
    m.cls_of_prompt.fill(-1);
    m.cls_of_prompt[37] = 0, m.cls_of_prompt[40] = 2;
    std::vector<Eigen::Vector3f> pts;
    for (int ag = 0; ag < 2; ++ag) {
      const Eigen::Vector3d st = ag == 0 ? person(t) : car(t);
      const uint64_t slot = ag == 0 ? (37u << 10 | 1) : (40u << 10 | 2);
      for (int k = 0; k < 300; ++k) {  // surface samples
        Eigen::Vector3d p;
        if (ag == 0) {
          const double a = 2 * M_PI * k / 60.0, z = 0.1 + 1.6 * (k % 60) / 60.0;
          p << st.x() + 0.25 * std::cos(a), st.y() + 0.25 * std::sin(a), z;
        } else {
          const double u = (k % 20) / 19.0 - 0.5, v = (k / 20) / 14.0 - 0.5;
          const double lx = 0.8 * u, ly = (k % 2 ? 0.23 : -0.23), z = 0.05 + 0.25 * (v + 0.5);
          p << st.x() + std::cos(st.z()) * lx - std::sin(st.z()) * ly, st.y() + std::sin(st.z()) * lx + std::cos(st.z()) * ly, z;
        }
        const Eigen::Vector3d pc = T_odom_cam.inverse() * p;
        if (pc.z() > 0.3) {
          const int u = static_cast<int>(K(0, 0) * pc.x() / pc.z() + K(0, 2)), v = static_cast<int>(K(1, 1) * pc.y() / pc.z() + K(1, 2));
          for (int dv = -1; dv <= 1; ++dv)
            for (int du = -1; du <= 1; ++du)
              if (u + du >= 0 && u + du < 160 && v + dv >= 0 && v + dv < 90) m.inst[(v + dv) * 160 + u + du] = slot;
        }
        // lidar sees the half facing the origin
        if ((p.head<2>() - st.head<2>()).dot(-st.head<2>()) > 0) pts.emplace_back(p.x() + nz(rng), p.y() + nz(rng), p.z());
      }
    }
    for (int k = 0; k < 2000; ++k) pts.emplace_back(-10 + 20 * (k % 50) / 50.0, -10 + 20 * (k / 50) / 40.0, 0.01);  // ground
    trk.drain(t + 0.07);
    trk.addMask(std::move(m));
    trk.addScan(static_cast<int64_t>((t + 0.05) * 1e9), pts, Eigen::Vector3d(0, 0, 0.3), 0.0, static_cast<int>(pts.size()));
    for (const auto& r : trk.drain(t + 0.05)) {
      ++n_scans;
      const double tm = r.stamp_ns * 1e-9 - 0.05;
      if (std::getenv("DYN_DEBUG")) {
        for (const auto& d : r.dets) if (d.cls == 0) std::printf("  t %.2f det %.2f %.2f n %d gate %d | gt %.2f %.2f\n", tm, d.xy.x(), d.xy.y(), d.n, d.gate, person(tm).x(), person(tm).y());
        for (const auto& tr : trk.tracks()) if (tr.cls == 0) std::printf("  t %.2f track %d conf %d x %.2f %.2f yaw %.2f v %.2f w %.2f hits %d\n", tm, tr.id, tr.confirmed, tr.x(0), tr.x(1), tr.x(2), tr.x(3), tr.x(4), tr.hits);
      }
      for (const auto& tr : trk.tracks()) {
        if (!tr.confirmed) continue;
        const Eigen::Vector3d g = tr.cls == 0 ? person(tm) : car(tm);
        (tr.cls == 0 ? err_p : err_c) += (tr.x.head<2>() - g.head<2>()).norm();
        n_err += tr.cls == 0;
        max_dt = std::max(max_dt, std::abs(tr.t - tm));
      }
    }
  }
  int np = 0, nc = 0;
  for (const auto& tr : trk.tracks()) {
    std::printf("track %d %s confirmed %d x %.2f y %.2f yaw %.2f v %.2f w %.2f sigma %.2f\n", tr.id, dynClassName(tr.cls),
                tr.confirmed, tr.x(0), tr.x(1), tr.x(2), tr.x(3), tr.x(4), tr.posSigma());
    np += tr.cls == 0 && tr.confirmed, nc += tr.cls == 2 && tr.confirmed;
  }
  check(n_scans >= 35, "scans processed");
  check(np == 1 && nc == 1, "one confirmed track each");
  check(n_err > 20 && err_p / n_err < 0.25, "person mean position error < 0.25 m");
  check(max_dt < 0.01, "tracks carry the time the objects were seen");  // 0.1 s off = 0.2 m at 2 m/s
  for (const auto& tr : trk.tracks()) {
    if (tr.cls == 0) check(std::abs(tr.x(3) - 1.3) < 0.3, "person speed ~1.3 m/s");
    if (tr.cls == 2) check(std::abs(tr.x(3) - 2.0) < 0.4 && std::abs(std::remainder(tr.x(2) - M_PI / 2, 2 * M_PI)) < 0.3, "car speed 2 m/s, heading +y");
  }
  std::vector<uint8_t> occ(W * H);
  const double tq = 39 * dt + 0.05;
  DynTracker::rasterize(trk.config(), trk.tracks(), tq, ox, oy, res, W, H, occ.data());
  const Eigen::Vector3d g = person(tq);
  const int ix = static_cast<int>((g.x() - ox) / res), iy = static_cast<int>((g.y() - oy) / res);
  check(occ[iy * W + ix] == 255, "dynamic layer: 255 at the person");
  const Eigen::Vector3d g1 = person(tq + 1.0);
  const int jx = static_cast<int>((g1.x() - ox) / res), jy = static_cast<int>((g1.y() - oy) / res);
  check(occ[jy * W + jx] > 0 && occ[jy * W + jx] < 255, "dynamic layer: predicted footprint 1 s ahead");
  auto mask = [&](const char* camera, double stamp) {
    DynMask m;
    m.camera = camera, m.stamp = stamp, m.H = 90, m.W = 160, m.K = K, m.T_odom_cam = T_odom_cam;
    m.inst.assign(90 * 160, 0);
    m.cls_of_prompt.fill(-1);
    trk.addMask(std::move(m));
  };
  mask("cam", 4.0), mask("cam2", 3.0);
  trk.addScan(4050000000, {}, Eigen::Vector3d(0, 0, 0.3), 0.0, 0);
  check(trk.drain(4.05).empty(), "a scan waits for a camera that is late");
  trk.dropCamera("cam2");
  check(trk.drain(4.05).size() == 1, "a scan does not wait for a dropped camera");
  std::printf(fails ? "DYN_TRACKER_CHECK_FAIL\n" : "DYN_TRACKER_CHECK_OK\n");
  return fails ? 1 : 0;
}
