#!/usr/bin/env python3
"""Write a local HTML page for aligning the bag (odom frame) to the world by hand, over satellite imagery.
usage: make_align_ui.py SIGNALS.npz BAG_LIDAR.npz LAT0 LON0 OUT.html

The page draws the EKF path and the tall structures the lidar saw (walls, trees: > 1.5 m above local ground) as an
overlay. Shift+drag moves it, the slider or [ ] rotates it (Shift+[ ] = 5 deg). The panel shows the odom -> world
transform: yaw (deg, odom x axis from east, counter-clockwise) and the lat/lon of the odom origin.
"""
import json
import sys

import numpy as np
from scipy import ndimage

sig, lid, lat0, lon0, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
s, B = np.load(sig), np.load(lid)
path = s["ekf/pos"][::40, :2]

# Tall structures: per 0.4 m cell, max z minus the 3 m local minimum; keep cells > 1.5 m, one point per cell.
xyz = B["xyz"].astype(np.float64)
res, half = 0.4, 40.0
n = int(2 * half / res)
ix, iy = ((xyz[:, 0] + half) / res).astype(int), ((xyz[:, 1] + half) / res).astype(int)
ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n) & (B["count"] >= 2)
mx = np.full((n, n), -1e9); mn = np.full((n, n), 1e9)
np.maximum.at(mx, (iy[ok], ix[ok]), xyz[ok, 2]); np.minimum.at(mn, (iy[ok], ix[ok]), xyz[ok, 2])
ground = ndimage.minimum_filter(mn, size=int(3 / res))
h = np.where((mx > -1e8) & (ground < 1e8), mx - ground, 0)
r, c = np.nonzero(h > 1.5)
tall = np.stack([(c + 0.5) * res - half, (r + 0.5) * res - half, h[r, c]], 1)
if len(tall) > 6000:
    tall = tall[np.random.default_rng(0).choice(len(tall), 6000, replace=False)]
centre = path.mean(0)

data = {"lat0": lat0, "lon0": lon0, "path": np.round(path, 2).tolist(), "tall": np.round(tall, 2).tolist(),
        "centre": np.round(centre, 2).tolist()}
html = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Align bag to world</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body,#map{margin:0;height:100%;font-family:sans-serif}
 #panel{position:absolute;top:10px;right:10px;z-index:1000;background:rgba(255,255,255,.93);padding:10px 12px;border-radius:6px;width:330px;font-size:13px}
 #panel input[type=range]{width:100%} #out{font-family:monospace;white-space:pre;background:#f3f3f3;padding:6px;margin-top:6px}
 button{margin-top:6px;margin-right:4px}
</style></head><body>
<div id="map"></div>
<div id="panel">
 <b>Align the bag to the world</b><br>
 <b>Shift + drag</b>: move overlay &nbsp; <b>[ ]</b>: rotate 1&deg; (Shift: 5&deg;)<br>
 <b>Arrow keys</b>: move 0.25 m (Shift: 2 m)<br>
 Red: driven path (start = green dot). Dots: walls/trees seen by the lidar (colour = height).<br>
 yaw <input id="yaw" type="range" min="-180" max="180" step="0.5" value="0">
 <label><input id="tallbox" type="checkbox" checked> show walls/trees</label>
 <label><input id="osm" type="checkbox"> OSM map instead of satellite</label>
 <div id="out"></div>
 <button id="copy">Copy</button><button id="save">Save JSON</button>
</div>
<script>
const D = __DATA__;
const R = 6378137.0, cl = Math.cos(D.lat0 * Math.PI / 180);
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {maxZoom: 22, maxNativeZoom: 19, attribution: 'Esri'});
const osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 22, maxNativeZoom: 19, attribution: '&copy; OpenStreetMap'});
const map = L.map('map', {preferCanvas: true, zoomSnap: 0.25}).setView([D.lat0, D.lon0], 19);
sat.addTo(map);
// state: odom -> local EN (metres around lat0/lon0): EN = Rot(yaw) * (p - centre) + T
let yaw = 0, T = [0, 0];
const toLL = (e, n) => [D.lat0 + n / R * 180 / Math.PI, D.lon0 + e / (R * cl) * 180 / Math.PI];
const fromLL = (ll) => [(ll.lng - D.lon0) * Math.PI / 180 * R * cl, (ll.lat - D.lat0) * Math.PI / 180 * R];
function xf(p) {
  const th = yaw * Math.PI / 180, x = p[0] - D.centre[0], y = p[1] - D.centre[1];
  return [Math.cos(th) * x - Math.sin(th) * y + T[0], Math.sin(th) * x + Math.cos(th) * y + T[1]];
}
const pathLine = L.polyline([], {color: 'red', weight: 3}).addTo(map);
const startDot = L.circleMarker([0, 0], {radius: 6, color: 'lime', fillOpacity: 1}).addTo(map);
const tallLayer = L.layerGroup().addTo(map);
const hcol = h => { const t = Math.min(1, (h - 1.5) / 8); return `rgb(${Math.round(255 * t)},${Math.round(200 * (1 - t) + 40)},255)`; };
const tallMarkers = D.tall.map(p => L.circleMarker([0, 0], {radius: 1.6, stroke: false, fillColor: hcol(p[2]), fillOpacity: 0.9}).addTo(tallLayer));
function redraw() {
  pathLine.setLatLngs(D.path.map(p => toLL(...xf(p))));
  startDot.setLatLng(toLL(...xf(D.path[0])));
  D.tall.forEach((p, i) => tallMarkers[i].setLatLng(toLL(...xf(p))));
  // odom origin in EN and lat/lon; yaw of odom x axis from east (CCW)
  const o = xf([0, 0]), ll = toLL(...o);
  const res = {odom_origin_lat: +ll[0].toFixed(8), odom_origin_lon: +ll[1].toFixed(8), odom_yaw_from_east_deg: +yaw.toFixed(2),
               odom_origin_EN_m_from_ref: [+o[0].toFixed(3), +o[1].toFixed(3)], ref_lat: D.lat0, ref_lon: D.lon0};
  document.getElementById('out').textContent = JSON.stringify(res, null, 1);
  window._res = res;
}
redraw();
document.getElementById('yaw').oninput = e => { yaw = +e.target.value; redraw(); };
document.getElementById('tallbox').onchange = e => e.target.checked ? tallLayer.addTo(map) : map.removeLayer(tallLayer);
document.getElementById('osm').onchange = e => { if (e.target.checked) { map.removeLayer(sat); osm.addTo(map); } else { map.removeLayer(osm); sat.addTo(map); } };
document.getElementById('copy').onclick = () => navigator.clipboard.writeText(JSON.stringify(window._res));
document.getElementById('save').onclick = () => { const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(window._res, null, 1)], {type: 'application/json'})); a.download = 'bag_alignment.json'; a.click(); };
document.addEventListener('keydown', e => {
  const k = e.key, big = e.shiftKey;
  if (k === '[' || k === '{') yaw += big ? 5 : 1; else if (k === ']' || k === '}') yaw -= big ? 5 : 1;
  else if (k.startsWith('Arrow')) { const d = big ? 2 : 0.25;
    if (k === 'ArrowLeft') T[0] -= d; if (k === 'ArrowRight') T[0] += d; if (k === 'ArrowUp') T[1] += d; if (k === 'ArrowDown') T[1] -= d; e.preventDefault(); }
  else return;
  yaw = ((yaw + 540) % 360) - 180; document.getElementById('yaw').value = yaw; redraw();
});
let drag = null;
map.on('mousedown', e => { if (!e.originalEvent.shiftKey) return; map.dragging.disable(); drag = {start: fromLL(e.latlng), T0: T.slice()}; });
map.on('mousemove', e => { if (!drag) return; const p = fromLL(e.latlng); T = [drag.T0[0] + p[0] - drag.start[0], drag.T0[1] + p[1] - drag.start[1]]; redraw(); });
map.on('mouseup', () => { if (drag) { drag = null; map.dragging.enable(); } });
</script></body></html>"""
open(out, "w").write(html.replace("__DATA__", json.dumps(data)))
print(f"wrote {out}: {len(path)} path points, {len(tall)} wall/tree points")
