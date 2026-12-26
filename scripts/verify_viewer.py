"""Verify STR R-Tree tiles, overview.bin, new CityGML 3.0 layers, GitHub Pages file limits, and JS syntax."""
import gzip
import json
import os
import re
import subprocess
import sys
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VIEWER = os.path.join(ROOT, "viewer")
TILES = os.path.join(VIEWER, "tiles")

with open(os.path.join(TILES, "rtree_index.json"), encoding="utf-8") as f:
    idx = json.load(f)

assert idx["meta"]["tile_count"] == 36
assert len(idx["tiles"]) == 36
assert not idx["rtree"]["leaf"], "R-Tree root should have internal branches"

# Verify new CityGML 3.0 Transportation, Vegetation, CityFurniture counts & strict planned filtering
c = idx["meta"]["counts"]
assert c["lane_traffic_spaces"] > 8000, f"Expected lane-level TrafficSpaces, got {c['lane_traffic_spaces']}"
assert c["individual_tracks"] > 300, f"Expected individual active OSM tracks, got {c['individual_tracks']}"
assert c["independent_osm_tracks"] > 0, f"Expected independent OSM tracks >20m from BDOT10k (e.g. Rakowiecka), got {c['independent_osm_tracks']}"
assert c["carved_road_lanes"] > 0, f"Expected carved road lanes (3.2m track difference), got {c['carved_road_lanes']}"
assert c["overture_matched_roads"] > 1000, f"Expected Overture matched roads, got {c['overture_matched_roads']}"
assert c["overture_matched_connectors"] > 500, f"Expected Overture matched connectors (<=5m), got {c['overture_matched_connectors']}"
assert c["green_medians"] > 100, f"Expected PTKM∩PTTR green medians, got {c['green_medians']}"
assert c["plant_covers"] > 500, f"Expected BDOT10k PlantCover polygons, got {c['plant_covers']}"
assert c["trees_total"] > 5000 and c["trees_monuments"] >= 60 and c["trees_coniferous"] > 500
assert c["transit_stops"] >= 350 and c["stops_with_shelter"] > 150 and c["stops_with_ref"] > 300, f"Unexpected OSM ZTM stop counts: {c}"
assert c["osm_platforms"] >= 100 and c["stops_on_osm_platform"] >= 50, f"Expected extruded OSM platforms, got {c.get('osm_platforms')}/{c.get('stops_on_osm_platform')}"
assert c["metro_stations"] == 5, f"Expected exactly 5 active Metro M1 stations, got {c['metro_stations']}"
assert c["osm_planned_rejected"] > 0, "Expected planned/proposed OSM objects to be filtered out"
metro_names = " ".join(m["name"].lower() for m in idx["metro"])
assert "sobieskiego" not in metro_names, f"Phantom planned station leaked into metro: {metro_names}"

# Verify overview.bin TOC includes PlantCover + Instanced Trees (and NO stray ov_rail_pos!)
ov_toc = idx["overview_toc"]
for req_key in ("pc_forest_pos", "pc_park_pos", "pc_grass_pos", "tree_inst", "ov_tram_pos", "plat_top_pos", "plat_wall_pos"):
    assert req_key in ov_toc and ov_toc[req_key]["count"] > 0, f"Missing/empty overview TOC entry: {req_key}"
assert "ov_rail_pos" not in ov_toc, "Legacy ov_rail_pos must not be in overview_toc"
assert idx["meta"].get("build_id"), "Expected build_id cache-buster in rtree_index.json"

# Verify every leaf tile binary & TOC bounds + GitHub 50MB limit
total_tiles_mb = 0.0
max_file_mb = 0.0
for t in idx["tiles"]:
    bp = os.path.join(VIEWER, t["bin"])
    mp = os.path.join(VIEWER, t["meta"])
    bsz = os.path.getsize(bp)
    msz = os.path.getsize(mp)
    total_tiles_mb += (bsz + msz) / (1024 * 1024)
    max_file_mb = max(max_file_mb, bsz / (1024 * 1024), msz / (1024 * 1024))
    with open(mp, encoding="utf-8") as mf:
        tm = json.load(mf)
    for k, e in tm["toc"].items():
        assert e["offset"] + e["bytes"] <= bsz, f"TOC overflow in {bp}:{k}"
    for req_k in ("lane_mark_pos", "sleeper_pos", "median_pos", "rail_tri_pos", "bus_pos", "bus_ids"):
        assert req_k in tm["toc"], f"Missing {req_k} in {mp}"
    # Verify split track MBRs are compact (max span <= 40m per <=25m segment!)
    tr_a = tm["toc"]["tr_aabb"]
    if tr_a["count"] > 0:
        import struct
        with open(bp, "rb") as bf:
            bf.seek(tr_a["offset"])
            vals = struct.unpack(f"<{tr_a['count']}f", bf.read(tr_a["bytes"]))
        for k in range(0, len(vals), 6):
            span = max(vals[k+2] - vals[k], vals[k+3] - vals[k+1])
            assert span <= 45.0, f"Oversized TRAN_TRACK MBR ({span:.1f} m) in {mp}"

ov_sz = os.path.getsize(os.path.join(TILES, "overview.bin"))
gz_sz = os.path.getsize(os.path.join(VIEWER, "data", "warszawa_mokotow_citygml3.gml.gz"))
max_gh_mb = max(max_file_mb, ov_sz / (1024 * 1024), gz_sz / (1024 * 1024))
assert max_gh_mb < 25.0, f"File exceeds safe GitHub Pages threshold: {max_gh_mb:.2f} MB"

# Verify gzipped CityGML header
with gzip.open(os.path.join(VIEWER, "data", "warszawa_mokotow_citygml3.gml.gz"), "rt", encoding="utf-8") as gf:
    head = gf.read(300)
assert "<core:CityModel" in head

print(f"R-Tree verified: 36 leaf tiles ({total_tiles_mb:.2f} MB total, max leaf {max_file_mb:.2f} MB)")
print(f"Overview: {ov_sz/(1024*1024):.2f} MB | CityGML.gz: {gz_sz/(1024*1024):.2f} MB | build_id: {idx['meta']['build_id']}")
print(f"Metro M1 active ({c['metro_stations']}): {[m['name'] for m in idx['metro']]} | Rejected planned OSM: {c['osm_planned_rejected']}")
print(f"GitHub Pages max published file: {max_gh_mb:.2f} MB (well under 50 MB warning / 100 MB limit!)")

# Verify JS ES-module syntax, R-Tree, Z-stack polygonOffset, and InstancedMesh builders
with open(os.path.join(VIEWER, "index.html"), encoding="utf-8") as f:
    html = f.read()
for needle in (
    "rtreeSearchBBox", "rtreeSearchRay", "probeTerrainAnalytic", "scheduleRender",
    "buildInstancedTrees", "buildInstancedTransitFurniture",
    "polygonOffsetFactor: -0.5", "polygonOffsetFactor: -1", "polygonOffsetFactor: -2", "polygonOffsetFactor: -3", "polygonOffsetFactor: -4",
):
    assert needle in html, f"Missing expected symbol in viewer/index.html: {needle}"
assert "ortho_mokotow_full.jpg" not in html, "Orthophoto texture should be removed from viewer/index.html"
assert "rail_tri_pos" in html and "BUILD_V" in html, "Expected cache-busted rail_tri_pos in viewer/index.html"
assert "overture_id" in html and "overture_lrs_between" in html and "permitted_relations" in html, "Expected Overture attributes in viewer/index.html"
assert "Line.threshold = 0.8" in html and "intersectObject" in html and "polygonOffsetFactor: -2.4" in html, "Expected exact raycasting & red busLane material in viewer/index.html"
assert "terrain: false" in html and "baseGroups.terrain.visible = false" in html, "Expected TINRelief terrain hidden by default"

match = re.search(r'<script type="module">([\s\S]*?)</script>', html)
assert match
tmp_mjs = os.path.join(VIEWER, "_syntax_check.mjs")
with open(tmp_mjs, "w", encoding="utf-8") as f:
    f.write(match.group(1))
res = subprocess.run(["node", "--check", tmp_mjs], capture_output=True, text=True)
os.remove(tmp_mjs)
if res.returncode != 0:
    print("JS SYNTAX ERROR:", res.stderr)
    sys.exit(1)
print(f"JS ES-module syntax check PASSED ({len(match.group(1))} chars)")

if "--http" in sys.argv:
    for path in ["/", "/viewer/", "/viewer/tiles/rtree_index.json", "/viewer/tiles/overview.bin", "/viewer/tiles/tile_00.bin", "/viewer/tiles/tile_00.json", "/viewer/data/warszawa_mokotow_citygml3.gml.gz"]:
        url = "http://127.0.0.1:8765" + path
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=5) as r:
            print(f"HTTP {r.status} | {r.headers.get('Content-Length'):>8} B | {url}")
print("ALL R-TREE, CITYGML 3.0 & GITHUB PAGES CHECKS PASSED!")
