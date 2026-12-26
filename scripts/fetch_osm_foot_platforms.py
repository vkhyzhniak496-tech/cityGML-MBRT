"""
Fetch active OSM footways, paths, and closed transit platform polygons (`public_transport=platform`,
`railway=platform`, `highway=platform`) for Mokotow OT_ADMS_A WGS84 bbox from Overpass API
and cache locally in `data/external/osm_mokotow_foot_platforms.json`.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_PATH = os.path.join(ROOT_DIR, "data", "external", "osm_mokotow_foot_platforms.json")

# Exact Mokotow OT_ADMS_A WGS84 bbox
S, W, N, E = 52.1620, 20.9795, 52.2212, 21.1072

QUERY = f"""[out:json][timeout:90];
(
  way["highway"="footway"]({S},{W},{N},{E});
  way["highway"="path"]({S},{W},{N},{E});
  way["public_transport"="platform"]({S},{W},{N},{E});
  way["railway"="platform"]({S},{W},{N},{E});
  way["highway"="platform"]({S},{W},{N},{E});
  relation["public_transport"="platform"]({S},{W},{N},{E});
  relation["railway"="platform"]({S},{W},{N},{E});
);
(._;>;);
out body;
"""

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    payload = urllib.parse.urlencode({"data": QUERY}).encode("utf-8")
    last_err = None
    for ep in ENDPOINTS:
        print(f"Querying {ep} ...", flush=True)
        try:
            req = urllib.request.Request(
                ep, data=payload,
                headers={"User-Agent": "cityGML-MBRT/1.0", "Content-Type": "application/x-www-form-urlencoded"},
            )
            with urllib.request.urlopen(req, timeout=110) as resp:
                raw = resp.read()
            data = json.loads(raw.decode("utf-8"))
            els = data.get("elements", [])
            if len(els) < 100:
                raise RuntimeError(f"Too few elements ({len(els)}) from {ep}")
            with open(OUT_PATH, "wb") as f:
                f.write(raw)
            ways = [e for e in els if e["type"] == "way"]
            plats = [e for e in ways if e.get("tags", {}).get("public_transport") == "platform" or e.get("tags", {}).get("railway") == "platform" or e.get("tags", {}).get("highway") == "platform"]
            foot = [e for e in ways if e.get("tags", {}).get("highway") == "footway"]
            paths = [e for e in ways if e.get("tags", {}).get("highway") == "path"]
            rels = [e for e in els if e["type"] == "relation"]
            print(
                f"Saved {OUT_PATH} ({len(raw)/1048576:.2f} MB) | elements={len(els)} | "
                f"footways={len(foot)}, paths={len(paths)}, platform_ways={len(plats)}, platform_rels={len(rels)}",
                flush=True,
            )
            return
        except Exception as exc:
            print(f"  Failed on {ep}: {exc}", flush=True)
            last_err = exc
            time.sleep(2)
    raise RuntimeError(f"All Overpass endpoints failed: {last_err}")


if __name__ == "__main__":
    main()
