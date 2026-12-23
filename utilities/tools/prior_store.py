#!/usr/bin/env python3
"""Build the column store (the prior the mapper's BEV kernel reads; hound_prior_build/column_store.py) from a tile set.
usage: prior_store.py TILESET_ROOT OUT_DIR --tiles I0 I1 J0 J1 [--sources hallpass als campus dep3] [--unclipped hallpass]
                      [--osm OVERPASS.json --osm-rules utilities/configs/osm_concepts.yaml] [--classes default]
Example (Gates/Allen, run from the data workspace ~/catkin_ws/src/hound_mujoco):
  prior_store.py data/prior_tiles/campus_v2 data/prior_store/gates_allen_v2_osm --tiles 17251 17258 164935 164938 \\
      --osm data/osm/campus_full_20261223.json --osm-rules ../hound_mapping/utilities/configs/osm_concepts.yaml"""
import argparse

from hound_prior_build.column_store import build_store

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("root"), ap.add_argument("out")
ap.add_argument("--tiles", type=int, nargs=4, required=True, metavar=("I0", "I1", "J0", "J1"), help="inclusive tile key ranges")
ap.add_argument("--classes", default=None, help="class table (default: hound_prior/prior_classes.yaml)")
ap.add_argument("--sources", nargs="+", default=["hallpass", "als", "campus", "dep3"], help="in priority order")
ap.add_argument("--unclipped", nargs="*", default=["hallpass"])
ap.add_argument("--clip-m", type=float, default=4.0)
ap.add_argument("--material-source", default="campus")
ap.add_argument("--semantic-z-tol", type=float, default=0.3)
ap.add_argument("--mat-conf", type=float, default=2.3)
ap.add_argument("--osm"), ap.add_argument("--osm-rules")
a = ap.parse_args()
if bool(a.osm) != bool(a.osm_rules):
    ap.error("--osm and --osm-rules go together")
meta = build_store(a.root, a.tiles, a.out, a.classes, a.sources, a.unclipped, a.clip_m, a.material_source,
                   a.semantic_z_tol, a.mat_conf, a.osm, a.osm_rules)
print(f"{a.out}: {meta['width']}x{meta['height']} cells, {meta['n_ranges']} ranges, palette {meta['n_palette']}")
