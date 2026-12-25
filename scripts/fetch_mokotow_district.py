"""
Fetch up-to-date external geospatial datasets covering the ENTIRE Mokotow administrative
district extracted from BDOT10k OT_ADMS_A (35.39 km^2, ~8.4 km x 6.2 km):
  1. GUGiK NMT (DTM_PL-EVRF2007-NH) at 5m resolution via 2x2 WCS tiles -> nmt_mokotow_full.asc
  2. GUGiK NMPT (DSM_PL-EVRF2007-NH) at 5m resolution via 2x2 WCS tiles -> nmpt_mokotow_full.asc
  3. GUGiK Ortofotomapa WMS (2560x1880 px) aligned to OT_ADMS_A bounds -> ortho_mokotow_full.jpg
  4. OpenStreetMap Overpass (`out meta` with timestamps) for major/local roads, railways,
     metro stations, and named buildings -> osm_mokotow_full_meta.json
"""
import concurrent.futures
import json
import math
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from shapely.geometry import Polygon

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXT_DIR = os.path.join(ROOT_DIR, "data", "external")
OUT_DIR = os.path.join(ROOT_DIR, "output")
os.makedirs(EXT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CityGML3MokotowFull/3.0"}
GML_NS = {"gml": "http://www.opengis.net/gml/3.2", "ot": "urn:gugik:specyfikacje:gmlas:bazaDanychObiektowTopograficznych10k:2.0"}

CELL_M = 5.0  # 5m grid across 8.4x6.2 km -> ~1688 x 1240 px (2x2 WCS tiles)
TILE_GRID = 2
BUF_M = 50.0


def log(msg):
    print(msg, flush=True)


def http_get(url, timeout=75):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.headers.get("Content-Type", "")


def epsg2180_to_wgs84(N, E):
    a = 6378137.0
    f = 1.0 / 298.257222101
    e2 = 2 * f - f * f
    e_p2 = e2 / (1 - e2)
    k0 = 0.9993
    lon0 = math.radians(19.0)
    x = E - 500000.0
    y = N - (-5300000.0)
    M = y / k0
    mu = M / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (
        mu
        + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu)
        + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
        + (151 * e1**3 / 96) * math.sin(6 * mu)
        + (1097 * e1**4 / 512) * math.sin(8 * mu)
    )
    C1 = e_p2 * math.cos(phi1) ** 2
    T1 = math.tan(phi1) ** 2
    N1 = a / math.sqrt(1 - e2 * math.sin(phi1) ** 2)
    R1 = a * (1 - e2) / (1 - e2 * math.sin(phi1) ** 2) ** 1.5
    D = x / (N1 * k0)
    lat = phi1 - (N1 * math.tan(phi1) / R1) * (
        D**2 / 2
        - (5 + 3 * T1 + 10 * C1 - 4 * C1**2 - 9 * e_p2) * D**4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1**2 - 252 * e_p2 - 3 * C1**2) * D**6 / 720
    )
    lon = lon0 + (
        D
        - (1 + 2 * T1 + C1) * D**3 / 6
        + (5 - 2 * C1 + 28 * T1 - 3 * C1**2 + 8 * e_p2 + 24 * T1**2) * D**5 / 120
    ) / math.cos(phi1)
    return math.degrees(lat), math.degrees(lon)


def extract_mokotow_adms():
    zf = zipfile.ZipFile(os.path.join(ROOT_DIR, "data", "1465_GML.zip"))
    root = ET.fromstring(zf.read("PL.PZGiK.330.1465/BDOT10k/PL.PZGiK.330.1465__OT_ADMS_A.xml"))
    for fm in root.findall("gml:featureMember", GML_NS):
        f = list(fm)[0]
        if f.findtext("ot:nazwa", "", GML_NS) == "Mokotów":
            pl = f.find(".//gml:exterior//gml:posList", GML_NS)
            nums = [float(x) for x in pl.text.split()]
            pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
            poly = Polygon(pts).buffer(0)
            meta = {
                "source": "BDOT10k OT_ADMS_A",
                "nazwa": "Mokotów",
                "lokalnyId": f.findtext("ot:lokalnyId", "", GML_NS),
                "wersja": f.findtext("ot:wersja", "", GML_NS),
                "crs": "EPSG:2180",
                "mokotow_bounds": [round(v, 2) for v in poly.bounds],
                "active_corridor_bounds": [round(v, 2) for v in poly.bounds],
                "area_km2": round(poly.area / 1e6, 2),
                "vertex_count": len(pts),
            }
            with open(os.path.join(OUT_DIR, "mokotow_adms_boundary.json"), "w", encoding="utf-8") as out:
                json.dump(meta, out, indent=2, ensure_ascii=False)
            log(f"[OT_ADMS_A] Full Mokotow loaded: {len(pts)} vertices, area={meta['area_km2']} km^2, bounds={meta['mokotow_bounds']}")
            return poly
    raise RuntimeError("Mokotow not found in OT_ADMS_A")


def parse_asc_bytes(raw):
    lines = raw.decode("utf-8", errors="ignore").splitlines()
    hdr = {}
    data_start = 0
    for i, ln in enumerate(lines[:10]):
        parts = ln.split()
        if len(parts) == 2 and parts[0][0].isalpha():
            hdr[parts[0].lower()] = float(parts[1])
            data_start = i + 1
        else:
            break
    arr = np.loadtxt(lines[data_start:], dtype=np.float64)
    return hdr, arr


def fetch_wcs_tile(name, base_url, coverage, e0, n0, e1, n1, px_w, px_h, tile_id):
    url = (
        f"{base_url}?SERVICE=WCS&VERSION=1.0.0&REQUEST=GetCoverage"
        f"&COVERAGE={urllib.parse.quote(coverage)}"
        f"&CRS=EPSG:2180&BBOX={e0:.2f},{n0:.2f},{e1:.2f},{n1:.2f}"
        f"&WIDTH={px_w}&HEIGHT={px_h}&FORMAT=AAIGRID"
    )
    for attempt in range(3):
        try:
            data, ct = http_get(url, timeout=85)
            head = data[:120].decode("utf-8", errors="ignore").lower()
            if "ncols" in head and "nrows" in head:
                hdr, arr = parse_asc_bytes(data)
                log(f"[{name} tile {tile_id}] OK {arr.shape} ({len(data)//1024} KB)")
                return hdr, arr
            log(f"[{name} tile {tile_id}] unexpected attempt {attempt+1}: ct={ct}, head={head[:80]!r}")
        except Exception as e:
            log(f"[{name} tile {tile_id}] attempt {attempt+1} err: {e}")
    raise RuntimeError(f"Failed to fetch {name} tile {tile_id}")


def fetch_tiled_wcs_district(name, base_url, coverage, out_path, e_min, n_min, e_max, n_max):
    # Snap extent cleanly to multiples of CELL_M * TILE_GRID
    step_snap = CELL_M * TILE_GRID
    e0_all = math.floor((e_min - BUF_M) / step_snap) * step_snap
    n0_all = math.floor((n_min - BUF_M) / step_snap) * step_snap
    e1_all = math.ceil((e_max + BUF_M) / step_snap) * step_snap
    n1_all = math.ceil((n_max + BUF_M) / step_snap) * step_snap

    total_w = int(round((e1_all - e0_all) / CELL_M))
    total_h = int(round((n1_all - n0_all) / CELL_M))
    tw = total_w // TILE_GRID
    th = total_h // TILE_GRID

    mosaic = np.full((total_h, total_w), -9999.0, dtype=np.float64)
    jobs = []
    for gy in range(TILE_GRID):
        for gx in range(TILE_GRID):
            te0 = e0_all + gx * tw * CELL_M
            te1 = te0 + tw * CELL_M
            tn0 = n0_all + gy * th * CELL_M
            tn1 = tn0 + th * CELL_M
            jobs.append((gx, gy, te0, tn0, te1, tn1, tw, th))

    log(f"[{name}] Fetching {len(jobs)} WCS tiles ({TILE_GRID}x{TILE_GRID}, {CELL_M}m/px) -> {total_w}x{total_h} grid...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {
            ex.submit(fetch_wcs_tile, name, base_url, coverage, te0, tn0, te1, tn1, pw, ph, f"{gx}_{gy}"): (gx, gy, pw, ph)
            for (gx, gy, te0, tn0, te1, tn1, pw, ph) in jobs
        }
        for fut in concurrent.futures.as_completed(fut_map):
            gx, gy, pw, ph = fut_map[fut]
            _, arr = fut.result()
            c_start = gx * pw
            r_start = (TILE_GRID - 1 - gy) * ph
            mosaic[r_start:r_start + arr.shape[0], c_start:c_start + arr.shape[1]] = arr

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"ncols        {total_w}\n")
        f.write(f"nrows        {total_h}\n")
        f.write(f"xllcorner    {e0_all:.2f}\n")
        f.write(f"yllcorner    {n0_all:.2f}\n")
        f.write(f"cellsize     {CELL_M:.2f}\n")
        f.write(f"nodata_value -9999\n")
        for r in range(total_h):
            f.write(" ".join(f"{v:.2f}" for v in mosaic[r]) + "\n")
    valid = mosaic[mosaic > -9000]
    log(f"[{name}] Full Mokotow mosaic saved -> {out_path} ({total_w}x{total_h}, valid={valid.size}/{mosaic.size}, range={valid.min():.2f}..{valid.max():.2f}m)")


def fetch_ortho_district(e_min, n_min, e_max, n_max):
    w_m = e_max - e_min
    h_m = n_max - n_min
    px_w = 2560
    px_h = int(round(px_w * (h_m / w_m)))
    out_path = os.path.join(EXT_DIR, "ortho_mokotow_full.jpg")
    for label, base_url in [
        ("StdRes", "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WMS/StandardResolution"),
        ("HighRes", "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WMS/HighResolution"),
    ]:
        url = (
            f"{base_url}?SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap"
            f"&LAYERS=Raster&STYLES=&SRS=EPSG:2180"
            f"&BBOX={e_min:.2f},{n_min:.2f},{e_max:.2f},{n_max:.2f}"
            f"&WIDTH={px_w}&HEIGHT={px_h}&FORMAT=image/jpeg"
        )
        try:
            data, ct = http_get(url, timeout=60)
            if data[:2] == b"\xff\xd8" and len(data) > 50000:
                with open(out_path, "wb") as f:
                    f.write(data)
                log(f"[ortho] SUCCESS ({label}): {len(data)//1024} KB ({px_w}x{px_h}) -> {out_path}")
                return
            log(f"[ortho] {label} non-jpeg: ct={ct}, len={len(data)}")
        except Exception as e:
            log(f"[ortho] {label} err: {e}")
    raise RuntimeError("Failed to fetch district orthophoto")


def fetch_osm_district_meta(e_min, n_min, e_max, n_max):
    """Fetch OSM attribute dictionary (with `out meta` timestamps) across full Mokotow."""
    s, w = epsg2180_to_wgs84(n_min, e_min)
    n, e = epsg2180_to_wgs84(n_max, e_max)
    # Query drivable roads, railways/trams, metro stations, and named buildings with timestamps
    query = (
        f"[out:json][timeout:60];"
        f"("
        f'way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|service|busway|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link)$"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f'way["railway"~"^(tram|rail|subway)$"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f'node["station"="subway"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f'way["building"]["name"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f");"
        f"out meta;>;out skel qt;"
    )
    out_path = os.path.join(EXT_DIR, "osm_mokotow_full_meta.json")
    for url in [
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]:
        try:
            post_data = urllib.parse.urlencode({"data": query}).encode("utf-8")
            req = urllib.request.Request(url, data=post_data, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=75) as resp:
                raw = resp.read()
            parsed = json.loads(raw.decode("utf-8"))
            els = parsed.get("elements", [])
            with_ts = sum(1 for x in els if "timestamp" in x)
            with open(out_path, "wb") as f:
                f.write(raw)
            log(f"[osm-full-meta] SUCCESS ({url}): {len(raw)//1024} KB, {len(els)} elements ({with_ts} with timestamp) -> {out_path}")
            return
        except Exception as ex:
            log(f"[osm-full-meta] {url} err: {ex}")
    raise RuntimeError("Failed to fetch district OSM metadata")


def main():
    mok_poly = extract_mokotow_adms()
    e_min, n_min, e_max, n_max = mok_poly.bounds

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                fetch_tiled_wcs_district,
                "nmt",
                "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMT/GRID1/WCS/DigitalTerrainModel",
                "DTM_PL-EVRF2007-NH",
                os.path.join(EXT_DIR, "nmt_mokotow_full.asc"),
                e_min, n_min, e_max, n_max,
            ),
            ex.submit(
                fetch_tiled_wcs_district,
                "nmpt",
                "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMPT/GRID1/WCS/DigitalSurfaceModel",
                "DSM_PL-EVRF2007-NH",
                os.path.join(EXT_DIR, "nmpt_mokotow_full.asc"),
                e_min, n_min, e_max, n_max,
            ),
            ex.submit(fetch_ortho_district, e_min, n_min, e_max, n_max),
            ex.submit(fetch_osm_district_meta, e_min, n_min, e_max, n_max),
        ]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    log("=== ALL FULL-MOKOTOW EXTERNAL DATA FETCHES DONE ===")


if __name__ == "__main__":
    main()
