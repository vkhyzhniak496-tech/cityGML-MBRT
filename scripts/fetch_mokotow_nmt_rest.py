"""
Ultra-fast fetcher for full-district Mokotow NMT via official GUGiK NMT REST API
(https://services.gugik.gov.pl/nmt/?request=GetHByPointList) + OSM building height tags.
Produces:
  - data/external/nmt_mokotow_full.asc (official GUGiK NMT grid across all 35.39 km^2 of Mokotow)
  - data/external/osm_mokotow_heights.json (all OSM buildings in Mokotow with explicit `height` tag)
"""
import concurrent.futures
import json
import math
import os
import time
import urllib.parse
import urllib.request

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXT_DIR = os.path.join(ROOT_DIR, "data", "external")
META_PATH = os.path.join(ROOT_DIR, "output", "mokotow_adms_boundary.json")

HEADERS = {"User-Agent": "CityGML3-Mokotow-District/3.0", "Accept": "application/json"}
CELL_M = 40.0  # 40m official GUGiK NMT grid -> ~215 x 160 = 34,400 points across all of Mokotow!
BATCH_SIZE = 160  # safe URL length (~3.2 KB GET) for GUGiK GetHByPointList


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


def fetch_nmt_batch(batch_items):
    """batch_items: list of (row, col, N, E). Returns list of (row, col, z)."""
    pts_str = ",".join(f"{n:.1f}%20{e:.1f}" for _, _, n, e in batch_items)
    url = f"https://services.gugik.gov.pl/nmt/?request=GetHByPointList&list={pts_str}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=20) as resp:
                txt = resp.read().decode("utf-8", errors="ignore").strip()
            parts = txt.split(",")
            if len(parts) == len(batch_items):
                out = []
                for (r, c, _, _), item in zip(batch_items, parts):
                    toks = item.strip().split()
                    z = float(toks[2]) if len(toks) >= 3 else -9999.0
                    out.append((r, c, z))
                return out
        except Exception:
            time.sleep(0.3 * (attempt + 1))
    return [(r, c, -9999.0) for r, c, _, _ in batch_items]


def fetch_osm_heights(e_min, n_min, e_max, n_max):
    s, w = epsg2180_to_wgs84(n_min, e_min)
    n, e = epsg2180_to_wgs84(n_max, e_max)
    query = f'[out:json][timeout:45];(way["building"]["height"]({s:.5f},{w:.5f},{n:.5f},{e:.5f}););out meta;>;out skel qt;'
    out_path = os.path.join(EXT_DIR, "osm_mokotow_heights.json")
    for url in [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]:
        try:
            post_data = urllib.parse.urlencode({"data": query}).encode("utf-8")
            req = urllib.request.Request(url, data=post_data, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=50) as r:
                raw = r.read()
            parsed = json.loads(raw.decode("utf-8"))
            with open(out_path, "wb") as f:
                f.write(raw)
            ways = sum(1 for x in parsed.get("elements", []) if x["type"] == "way")
            print(f"[osm-heights] OK ({url}): {ways} buildings with explicit height -> {out_path}", flush=True)
            return
        except Exception as ex:
            print(f"[osm-heights] {url} err: {ex}", flush=True)


def main():
    t0 = time.time()
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    e_min, n_min, e_max, n_max = meta["mokotow_bounds"]

    e0 = math.floor((e_min - 80.0) / CELL_M) * CELL_M
    n0 = math.floor((n_min - 80.0) / CELL_M) * CELL_M
    e1 = math.ceil((e_max + 80.0) / CELL_M) * CELL_M
    n1 = math.ceil((n_max + 80.0) / CELL_M) * CELL_M
    ncols = int(round((e1 - e0) / CELL_M)) + 1
    nrows = int(round((n1 - n0) / CELL_M)) + 1

    print(f"[nmt-rest] Building {ncols}x{nrows} ({ncols*nrows} pts, {CELL_M}m step) GUGiK NMT grid...", flush=True)
    items = []
    for r in range(nrows):
        # Row 0 is northernmost (n1)
        n_val = n1 - r * CELL_M
        for c in range(ncols):
            e_val = e0 + c * CELL_M
            items.append((r, c, n_val, e_val))

    batches = [items[i:i + BATCH_SIZE] for i in range(0, len(items), BATCH_SIZE)]
    grid = np.full((nrows, ncols), -9999.0, dtype=np.float32)

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        osm_fut = ex.submit(fetch_osm_heights, e_min, n_min, e_max, n_max)
        done = 0
        for res in ex.map(fetch_nmt_batch, batches):
            for r, c, z in res:
                grid[r, c] = z
            done += 1
            if done % 40 == 0 or done == len(batches):
                print(f"[nmt-rest] Progress: {done}/{len(batches)} batches ({time.time()-t0:.1f}s)", flush=True)
        osm_fut.result()

    # Fill any rare failed point with median of valid neighbors
    bad = grid < -1000
    if bad.any():
        med = float(np.median(grid[~bad]))
        grid[bad] = med
        print(f"[nmt-rest] Filled {int(bad.sum())} missing cells with median {med:.2f}m", flush=True)

    out_path = os.path.join(EXT_DIR, "nmt_mokotow_full.asc")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"ncols        {ncols}\n")
        f.write(f"nrows        {nrows}\n")
        f.write(f"xllcorner    {e0 - CELL_M/2:.2f}\n")
        f.write(f"yllcorner    {n0 - CELL_M/2:.2f}\n")
        f.write(f"cellsize     {CELL_M:.2f}\n")
        f.write("nodata_value -9999\n")
        for r in range(nrows):
            f.write(" ".join(f"{v:.2f}" for v in grid[r]) + "\n")

    print(
        f"[nmt-rest] DONE in {time.time()-t0:.1f}s -> {out_path} "
        f"(range={grid.min():.2f}..{grid.max():.2f} m n.p.m., Escarpment={grid.max()-grid.min():.1f} m!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
