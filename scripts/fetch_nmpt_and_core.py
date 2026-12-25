import os, sys, urllib.request, urllib.parse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import bbox

LL_N, LL_E, UR_N, UR_E = bbox.BBOX_2180
BUF = 30.0
e_min, e_max = LL_E - BUF, UR_E + BUF
n_min, n_max = LL_N - BUF, UR_N + BUF
width = int(round(e_max - e_min))
height = int(round(n_max - n_min))
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "external")
HEADERS = {"User-Agent": "Mozilla/5.0 CityGML3Builder/1.0"}

# 1. core.xsd
for url in [
    "https://schemas.opengis.net/citygml/3.0/core.xsd",
    "https://schemas.opengis.net/citygml/core/3.0/core.xsd",
]:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as r:
            d = r.read()
        with open(os.path.join(OUT_DIR, "citygml3_xsd", "core.xsd"), "wb") as f:
            f.write(d)
        print(f"OK core.xsd from {url} ({len(d)} bytes)", flush=True)
        break
    except Exception as e:
        print(f"core.xsd {url}: {e}", flush=True)

# 2. NMPT (DSM) via WCS 1.0.0 AAIGRID (exact format that worked for NMT!)
nmpt_url = (
    "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMPT/GRID1/WCS/DigitalSurfaceModel"
    f"?SERVICE=WCS&VERSION=1.0.0&REQUEST=GetCoverage&COVERAGE=DSM_PL-EVRF2007-NH"
    f"&CRS=EPSG:2180&BBOX={e_min:.2f},{n_min:.2f},{e_max:.2f},{n_max:.2f}"
    f"&WIDTH={width}&HEIGHT={height}&FORMAT=AAIGRID"
)
print(f"Fetching NMPT AAIGRID ({width}x{height})...", flush=True)
try:
    req = urllib.request.Request(nmpt_url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=90) as r:
        data = r.read()
    head = data[:200].decode("utf-8", errors="ignore")
    if "ncols" in head.lower():
        out = os.path.join(OUT_DIR, "nmpt_bbox.asc")
        with open(out, "wb") as f:
            f.write(data)
        print(f"SUCCESS NMPT: {len(data)} bytes -> {out}", flush=True)
    else:
        print(f"NMPT unexpected: {head[:150]!r}", flush=True)
except Exception as e:
    print(f"NMPT err: {e}", flush=True)
