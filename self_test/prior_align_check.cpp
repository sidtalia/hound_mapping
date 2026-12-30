// alignPriorAt against the exact 3D transform: a prior point near the robot must land within a few cm, 200 m from the
// prior origin and with a tilt, where a pose without the slope is off by decimetres at 15 m.
#include <algorithm>
#include <cstdio>

#include "hound_mapping/prior_columns_gpu.hpp"

int main() {
  using namespace Eigen;
  Isometry3d T = Isometry3d::Identity();   // T_odom_prior: yaw -72 deg, 1 deg of roll and of pitch
  T.linear() = (AngleAxisd(-1.264, Vector3d::UnitZ()) * AngleAxisd(0.0175, Vector3d::UnitY()) *
                AngleAxisd(-0.0175, Vector3d::UnitX())).toRotationMatrix();
  T.translation() = Vector3d(-97.9, 9.6, -37.9);
  const Vector3d prior_robot(180.0, 90.0, 40.0);
  hound_mapping::PriorColumnsDev d;
  hound_mapping::alignPriorAt(T, T * prior_robot, &d);
  double worst_xy = 0, worst_z = 0, no_slope = 0;
  for (int i = 0; i < 360; i += 15) {
    const double a = i * M_PI / 180;
    const Vector3d p = prior_robot + Vector3d(15 * std::cos(a), 15 * std::sin(a), 0.0), o = T * p;
    const double c = std::cos(d.yaw), s = std::sin(d.yaw);
    const double x = c * p.x() - s * p.y() + d.tx, y = s * p.x() + c * p.y() + d.ty;
    worst_xy = std::max(worst_xy, std::hypot(x - o.x(), y - o.y()));
    worst_z = std::max(worst_z, std::abs(p.z() + d.tz + d.gx * (x - d.x0) + d.gy * (y - d.y0) - o.z()));
    no_slope = std::max(no_slope, std::abs(p.z() + d.tz - o.z()));
  }
  std::printf("15 m from the robot: xy %.3f m, z %.3f m (without the slope %.3f m)\n", worst_xy, worst_z, no_slope);
  if (worst_xy > 0.02 || worst_z > 0.02 || no_slope < 0.2) return std::puts("FAILED"), 1;
  return std::puts("ok"), 0;
}
