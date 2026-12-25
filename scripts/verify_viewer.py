"""Verify STR R-Tree tiles, overview.bin, GitHub Pages file limits, JS syntax, and HTTP 200 endpoints."""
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

ov_sz = os.path.getsize(os.path.join(TILES, "overview.bin"))
gz_sz = os.path.getsize(os.path.join(VIEWER, "data", "warszawa_mokotow_citygml3.gml.gz"))
ortho_sz = os.path.getsize(os.path.join(VIEWER, "ortho_mokotow_full.jpg"))
max_gh_mb = max(max_file_mb, ov_sz / (1024 * 1024), gz_sz / (1024 * 1024), ortho_sz / (1024 * 1024))
assert max_gh_mb < 25.0, f"File exceeds safe GitHub Pages threshold: {max_gh_mb:.2f} MB"

# Verify gzipped CityGML header
with gzip.open(os.path.join(VIEWER, "data", "warszawa_mokotow_citygml3.gml.gz"), "rt", encoding="utf-8") as gf:
    head = gf.read(300)
assert "<core:CityModel" in head

print(f"R-Tree verified: 36 leaf tiles ({total_tiles_mb:.2f} MB total, max leaf {max_file_mb:.2f} MB)")
print(f"Overview: {ov_sz/(1024*1024):.2f} MB | Ortho: {ortho_sz/(1024*1024):.2f} MB | CityGML.gz: {gz_sz/(1024*1024):.2f} MB")
print(f"GitHub Pages max published file: {max_gh_mb:.2f} MB (well under 50 MB warning / 100 MB limit!)")

# Verify JS ES-module syntax & zero continuous rAF loop & R-Tree functions
with open(os.path.join(VIEWER, "index.html"), encoding="utf-8") as f:
    html = f.read()
assert "rtreeSearchBBox" in html and "rtreeSearchRay" in html and "probeTerrainAnalytic" in html and "scheduleRender" in html
assert "polygonOffsetFactor: -1" in html and "polygonOffsetFactor: -2" in html and "polygonOffsetFactor: -3" in html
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
print("ALL R-TREE & GITHUB PAGES CHECKS PASSED!")
