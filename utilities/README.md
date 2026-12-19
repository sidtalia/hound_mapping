# utilities: offline map processing

Everything here runs on a workstation, not on the robot. It turns outside data (CAD, meshes, airborne lidar, 3DEP
terrain, OSM) and the robot's own bags into prior maps for the mapper. The robot needs only `hound_prior` (the
runtime tile format and loader, at the repo root).

## Install

```bash
pip install -e "hound_mapping[all]"          # everything below
pip install -e "hound_mapping[build,dxf]"    # or only the readers you need
```

| extra | brings | needed by |
|---|---|---|
| `geo` | pyproj | lat/lon <-> UTM (`TileGrid.to_utm`), IFC georeferencing, `points` reader |
| `build` | geo + matplotlib | tile builder (polygon rasterising), plots |
| `ifc` | ifcopenshell 0.8.4.post1 | IFC / Revit-exported buildings (0.9+ needs glibc >= 2.32) |
| `dxf` | ezdxf | DXF floor plans |
| `mesh` | trimesh | meshes (glTF / OBJ / PLY) |
| `lidar` | laspy + lazrs | `fetch_3dep.py` |
| `bag` | rosbags | bag extraction, alignment, structure and material tools |
| `viz` | viser | `align3d_viser.py` |

A reader whose extra is missing fails with the `pip install` line that fixes it.

## Layout

```
hound_prior_build/   builder.py (tile sets from a config), geometry.py (rasterising),
                     adapters/ ifc, dxf, mesh, hallpass, points (airborne lidar), terrain (heightfields, bag)
tools/               command-line tools (below)
configs/             tile set configs (tiles_*.yaml), traction_sidecar.yaml
self_test/           check_prior_tiles.py: synthetic IFC / DXF / mesh / HallPass / lidar inputs, 62 checks
```

## Data

Paths inside configs are relative to the data workspace, which for now is `~/catkin_ws/src/hound_mujoco` (its `data/`
holds the bag extracts, 3DEP, OSM, HallPass and the built tile sets). Run the tools from there:

```bash
cd ~/catkin_ws/src/hound_mujoco
.venv/bin/python ../hound_mapping/utilities/tools/prior_tiles.py build ../hound_mapping/utilities/configs/tiles_allen_v1.yaml
```

HallPass data (UW internal drawings) stays within UW: never commit it, publish it or upload it.

## Tools

| step | tools |
|---|---|
| bag extraction | `extract_bag.py` (low-rate signals), `aggregate_lidar.py` (lidar map, odom frame) |
| alignment to the world | `make_align_ui.py` (by hand, over imagery), `align_3dep.py` (coarse FFT), `refine_align.py`, `align3d_viser.py` |
| terrain | `fetch_3dep.py`, `bag_ground.py`, `gp_terrain.py` (two-scale GP), `score_terrain.py` |
| structures and materials | `structures.py`, `structure_features.py`, `structure_class.py`, `yoloe_colmax_world.py`, `material_map.py`, `project_structures.py` |
| prior export | `export_prior.py` (one grid in a Jetson map frame) |
| prior tiles | `prior_tiles.py` build / query / info / compare |
| fusion prototypes | `prior_kf_proto.py` (Kalman elevation update), `prior_sem_proto.py` (grass / paved posterior), `kf_bootstrap.py` |

The fusion prototypes are offline Python references for the on-robot fusion, which belongs in the mapper itself.

## Check

```bash
python utilities/self_test/check_prior_tiles.py      # exit 1 if a check fails
```
