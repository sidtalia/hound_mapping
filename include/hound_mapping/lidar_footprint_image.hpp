#pragma once
// Lidar depth image where each point also fills the pixels of one voxel's angular footprint at its range,
// so a fine image (1 px = 1 voxel at the projective range) does not lose hits closer than that range.
// nvblox reads one pixel per voxel centre; with plain binning most near voxels read an empty pixel.
// Per pixel (user rule, 2026-12-20):
//  - a real hit (the point's own pixel) beats any fill; among real hits the nearest depth wins (as nvblox);
//  - among fills, the point whose ray is angularly closest to the pixel centre wins, then the nearest depth.
// Empty pixels stay 0 (nvblox skips them). Same projection as nvblox::Lidar::project.

#include <nvblox/core/cuda_stream.h>
#include <nvblox/core/unified_vector.h>
#include <nvblox/sensors/image.h>
#include <nvblox/sensors/lidar.h>
#include <nvblox/sensors/pointcloud.h>

namespace hound_mapping {

/// cloud_S: device points in the lidar frame. keys: scratch, resized here (one uint64 per pixel).
void lidarFootprintDepthImage(const nvblox::Pointcloud& cloud_S, const nvblox::Lidar& lidar, float voxel_size_m,
                              nvblox::DepthImage* out, nvblox::device_vector<unsigned long long>* keys,
                              const nvblox::CudaStream& stream);

}  // namespace hound_mapping
