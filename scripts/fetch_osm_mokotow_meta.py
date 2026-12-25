"""Fast resilient Overpass fetcher (`out meta` with timestamps) for full Mokotow district."""
import json
import math
import os
import urllib.parse
import urllib.request

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXT_DIR = os.path.join(ROOT_DIR, "data", "external")
OUT_PATH = os.path.join(EXT_DIR, "osm_mokotow_full_meta.json")
META_PATH = os.path.join(ROOT_DIR, "output", "mokotow_adms_boundary.json")

HEADERS = {
    "User-Agent": "CityGML3-Mokotow-Research/1.0",
    "Accept": "application/json",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
}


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


def main():
    with open(META_PATH, encoding="utf-8") as f:
        b = json.load(f)["mokotow_bounds"]
    s, w = epsg2180_to_wgs84(b[1], b[0])
    n, e = epsg2180_to_wgs84(b[3], b[2])
    query = (
        f"[out:json][timeout:60];"
        f"("
        f'way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|busway|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link)$"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f'way["railway"~"^(tram|rail|subway)$"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f'node["station"="subway"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f'way["building"]["name"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f");"
        f"out meta;>;out skel qt;"
    )
    for url in [
        "https://overpass-api.de/api/interpreter",
        "https://lz4.overpass-api.de/api/interpreter",
        "https://z.overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]:
        try:
            post_data = urllib.parse.urlencode({"data": query}).encode("utf-8")
            req = urllib.request.Request(url, data=post_data, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=75) as resp:
                raw = resp.read()
            parsed = json.loads(raw.decode("utf-8"))
            els = parsed.get("elements", [])
            with_ts = sum(1 for x in els if "timestamp" in x)
            with open(OUT_PATH, "wb") as f:
                f.write(raw)
            print(f"SUCCESS ({url}): {len(raw)//1024} KB, {len(els)} elements ({with_ts} with timestamp)", flush=True)
            return
        except Exception as ex:
            print(f"FAIL {url}: {ex}", flush=True)
    raise RuntimeError("All Overpass mirrors failed")


if __name__ == "__main__":
    main()
