cmake_minimum_required(VERSION 3.18)
project(hound_mapping)

enable_language(CUDA)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs photo)
find_package(CUDAToolkit REQUIRED)
find_package(glog REQUIRED)
find_package(gflags REQUIRED)
find_package(nvblox REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/LocalMap.msg"
  DEPENDENCIES std_msgs nav_msgs geometry_msgs sensor_msgs
)

add_library(hound_mapping_core
  src/mapper_core.cpp
  src/elevation_cost.cpp
  src/prior_bev_gpu.cpp
  src/lethal_overlay_gpu.cpp
  cuda/tsdf_color_to_bev.cu
  cuda/prior_columns_gpu.cu
  cuda/soft_appearance_integrator.cu
  cuda/soft_feature_map.cu
  cuda/mask_map.cu
  cuda/lidar_footprint_image.cu
)
target_include_directories(hound_mapping_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(hound_mapping_core
  nvblox::nvblox_lib
  ${OpenCV_LIBS}
  CUDA::cudart
)
target_compile_features(hound_mapping_core PUBLIC cxx_std_17)
set_target_properties(hound_mapping_core PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  CUDA_ARCHITECTURES "87"
)
target_compile_options(hound_mapping_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
)

add_executable(mapping_node src/mapping_node.cpp)
target_include_directories(mapping_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
ament_target_dependencies(mapping_node
  rclcpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  visualization_msgs
  std_msgs
  std_srvs
  tf2_msgs
)
target_link_libraries(mapping_node
  hound_mapping_core
  nvblox::nvblox_lib
  ${OpenCV_LIBS}
)
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")
target_link_libraries(mapping_node "${cpp_typesupport_target}")
target_compile_features(mapping_node PUBLIC cxx_std_17)

add_executable(smoke_rail_mapper src/smoke_rail_mapper.cpp)
ament_target_dependencies(smoke_rail_mapper rclcpp)
target_link_libraries(smoke_rail_mapper
  hound_mapping_core
  nvblox::nvblox_lib
  ${OpenCV_LIBS}
)
target_compile_features(smoke_rail_mapper PUBLIC cxx_std_17)

add_executable(layercake_to_mesh_node src/layercake_to_mesh_node.cpp)
ament_target_dependencies(layercake_to_mesh_node
  rclcpp
  std_srvs
)
target_link_libraries(layercake_to_mesh_node
  hound_mapping_core
  nvblox::nvblox_lib
)
target_compile_features(layercake_to_mesh_node PUBLIC cxx_std_17)

# Pre-run check: soft feature layer equals nvblox FeatureLayer (first 8 channels), BEV readout.
add_executable(soft_feature_check self_test/soft_feature_check.cu)
target_link_libraries(soft_feature_check hound_mapping_core nvblox::nvblox_lib)
set_target_properties(soft_feature_check PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_ARCHITECTURES "87")
target_compile_options(soft_feature_check PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

# Pre-run check: mask layer (int8 log-odds per prompt) against a CPU reference, BEV bits.
add_executable(mask_map_check self_test/mask_map_check.cu)
target_link_libraries(mask_map_check hound_mapping_core nvblox::nvblox_lib)
set_target_properties(mask_map_check PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_ARCHITECTURES "87")
target_compile_options(mask_map_check PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

# Pre-run check: dynamic-agent CTRV tracker on synthetic tracks (self_test/dyn_tracker_check.cpp).
add_executable(dyn_tracker_check self_test/dyn_tracker_check.cpp src/dyn_tracker.cpp)
target_include_directories(dyn_tracker_check PRIVATE include)
target_link_libraries(dyn_tracker_check nvblox::nvblox_lib)  # for its Eigen; the tracker itself is plain C++

# Pre-run check: pose of the prior column store at the robot (self_test/prior_align_check.cpp).
add_executable(prior_align_check self_test/prior_align_check.cpp)
target_include_directories(prior_align_check PRIVATE include)
target_link_libraries(prior_align_check nvblox::nvblox_lib)  # for its Eigen

# Pre-run check: terrain hugger floor rule on a synthetic scene of occupancy bits (self_test/terrain_hugger_check.cu).
add_executable(terrain_hugger_check self_test/terrain_hugger_check.cu)
target_include_directories(terrain_hugger_check PRIVATE include)
set_target_properties(terrain_hugger_check PROPERTIES CUDA_ARCHITECTURES "87")

# Pre-run check: footprint-filled lidar image (real pixels = nvblox conversion, fills = CPU rule).
add_executable(lidar_footprint_check self_test/lidar_footprint_check.cu)
target_link_libraries(lidar_footprint_check hound_mapping_core nvblox::nvblox_lib)
set_target_properties(lidar_footprint_check PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_ARCHITECTURES "87")
target_compile_options(lidar_footprint_check PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

add_executable(layercake_to_bev src/layercake_to_bev.cpp)
target_link_libraries(layercake_to_bev
  hound_mapping_core
  nvblox::nvblox_lib
  ${OpenCV_LIBS}
  glog::glog
)
target_compile_features(layercake_to_bev PUBLIC cxx_std_17)

# Optional dora node (no ROS at runtime). Needs the dora C++ node API and Arrow; see dora/README.md.
#   colcon build --packages-select hound_mapping --cmake-args -DHOUND_DORA_ROOT=<dora checkout, cargo build -p dora-node-api-cxx --release done> -DHOUND_ARROW_DIR=<dir with include/ and libarrow.so.*>
if(HOUND_DORA_ROOT)
  find_package(yaml-cpp REQUIRED)
  set(HOUND_DORA_BRIDGE ${HOUND_DORA_ROOT}/target/cxxbridge/dora-node-api-cxx/install)
  file(GLOB HOUND_ARROW_LIB ${HOUND_ARROW_DIR}/libarrow.so.[0-9]*)
  if(NOT HOUND_ARROW_LIB)
    message(FATAL_ERROR "HOUND_ARROW_DIR: no libarrow.so.* in '${HOUND_ARROW_DIR}'")
  endif()
  list(GET HOUND_ARROW_LIB 0 HOUND_ARROW_LIB)
  add_executable(hound_mapping_dora
    dora/mapping_dora_node.cpp
    src/dyn_tracker.cpp
    ${HOUND_DORA_BRIDGE}/dora-node-api.cc
  )
  target_include_directories(hound_mapping_dora PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/dora ${HOUND_DORA_BRIDGE} ${HOUND_ARROW_DIR}/include)
  target_link_libraries(hound_mapping_dora
    hound_mapping_core
    nvblox::nvblox_lib
    ${OpenCV_LIBS}
    glog::glog
    yaml-cpp
    ${HOUND_DORA_ROOT}/target/release/libdora_node_api_cxx.a
    ${HOUND_ARROW_LIB}
    pthread dl z
  )
  set_target_properties(hound_mapping_dora PROPERTIES BUILD_RPATH ${HOUND_ARROW_DIR} INSTALL_RPATH ${HOUND_ARROW_DIR})
  target_compile_features(hound_mapping_dora PUBLIC cxx_std_17)
  install(TARGETS hound_mapping_dora RUNTIME DESTINATION lib/${PROJECT_NAME})
endif()

install(TARGETS
  hound_mapping_core mapping_node smoke_rail_mapper layercake_to_mesh_node
  layercake_to_bev soft_feature_check mask_map_check terrain_hugger_check dyn_tracker_check lidar_footprint_check
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)
install(PROGRAMS
  scripts/generate_rail_dataset.py
  scripts/viser_rail_compare.py
  scripts/author_lethal_map.py
  scripts/author_lethal_rviz.py
  scripts/show_mesh.py
  scripts/smoke_multicam_rail.sh
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY sim
  DESTINATION share/${PROJECT_NAME}
)
install(DIRECTORY include/
  DESTINATION include
)

ament_export_dependencies(
  rclcpp sensor_msgs geometry_msgs nav_msgs visualization_msgs std_msgs
  tf2_msgs nvblox
)
ament_export_include_directories(include)
ament_package()
