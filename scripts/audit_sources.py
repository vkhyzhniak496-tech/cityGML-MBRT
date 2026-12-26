"""
Step 1: Domain-Master Authority Audit of all local datasets in `data/` for Mokotow (OT_ADMS_A):
  - OpenStreetMap (osm_mokotow_full_meta.json + osm_mokotow_stops_cycle.json):
      stops/platforms (ref, shelter, bench, bin, tactile_paving, lit),
      active rail/tram tracks, directional lanes (lanes:forward/backward, turn:lanes, bus:lanes),
      and ground-floor POIs (amenity, shop, office).
  - Overture Maps (data/cache/overture_mokotow_transport.parquet):
      LRS `between` coverage, speed_limits, road_surface, width_rules, access_restrictions,
      and connectors with prohibited_transitions.
  - BDOT10k (data/1465_GML.zip clipped to OT_ADMS_A):
      OT_BUBD_A (FOBUD, storeys, lokalnyId), OT_OIPR_P (trees & natural monuments),
      OT_PTLZ_A / OT_PTTR_A / OT_PTUT_A, OT_SKJZ_L, OT_PTKM_A.
"""
import collections
import json
import os
import sys

import duckdb
from shapely.geometry import Point

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from pipeline.config import OSM_MAIN_JSON, OSM_STOPS_CYCLE_JSON, OUT_DIR, OVERTURE_PARQUET
from pipeline.geo_utils import wgs84_to_2180
from pipeline.sources.bdot10k import BDOT10kSource
from pipeline.sources.osm_source import is_planned_or_construction


def audit_osm(bdot):
    seen_ids = set()
    stops_cnt = collections.Counter()
    stop_attrs = collections.Counter()
    rail_cnt = collections.Counter()
    road_attrs = collections.Counter()
    poi_cnt = collections.Counter()
    rejected = 0

    for path in (OSM_MAIN_JSON, OSM_STOPS_CYCLE_JSON):
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        nodes = {}
        for el in data.get("elements", []):
            if el["type"] == "node":
                e, n = wgs84_to_2180(el["lat"], el["lon"])
                nodes[el["id"]] = (e, n)
        for el in data.get("elements", []):
            key = (el["type"], el["id"])
            if key in seen_ids:
                continue
            tags = el.get("tags", {})
            if not tags:
                continue
            seen_ids.add(key)
            if is_planned_or_construction(tags):
                rejected += 1
                continue

            # Check spatial containment in Mokotow
            in_mok = False
            if el["type"] == "node" and el["id"] in nodes:
                e, n = nodes[el["id"]]
                in_mok = bdot.prep_mokotow.contains(Point(e, n))
            elif el["type"] == "way":
                pts = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
                if pts:
                    mx = sum(p[0] for p in pts) / len(pts)
                    my = sum(p[1] for p in pts) / len(pts)
                    in_mok = bdot.prep_mokotow.contains(Point(mx, my))
            if not in_mok:
                continue

            # Stops & platforms
            is_stop = (
                tags.get("highway") == "bus_stop"
                or tags.get("railway") == "tram_stop"
                or tags.get("public_transport") in ("platform", "stop_position")
            )
            if is_stop:
                stops_cnt["total_stop_elements"] += 1
                if tags.get("highway") == "bus_stop":
                    stops_cnt["highway=bus_stop"] += 1
                if tags.get("railway") == "tram_stop":
                    stops_cnt["railway=tram_stop"] += 1
                if tags.get("public_transport") == "platform":
                    stops_cnt["public_transport=platform"] += 1
                if tags.get("public_transport") == "stop_position":
                    stops_cnt["public_transport=stop_position"] += 1
                for k in ("name", "ref", "network", "shelter", "bench", "bin", "tactile_paving", "lit"):
                    if tags.get(k):
                        stop_attrs[k] += 1

            # Active rail tracks
            rw = tags.get("railway", "")
            if el["type"] == "way" and rw in ("tram", "rail", "subway"):
                rail_cnt[f"railway={rw}"] += 1

            # Directional road lane tags
            if el["type"] == "way" and tags.get("highway"):
                road_attrs["total_highway_ways"] += 1
                for k in ("lanes", "lanes:forward", "lanes:backward", "turn:lanes", "turn:lanes:forward", "turn:lanes:backward", "bus:lanes", "bus:lanes:forward", "psv:lanes", "busway", "cycleway", "maxspeed", "surface"):
                    if tags.get(k):
                        road_attrs[k] += 1

            # Building / ground-floor POIs
            for pk in ("amenity", "shop", "office"):
                if tags.get(pk):
                    poi_cnt[pk] += 1

    return {
        "rejected_planned_disused": rejected,
        "stops": dict(stops_cnt),
        "stop_attributes": dict(stop_attrs),
        "active_rail_tracks": dict(rail_cnt),
        "road_lane_tags": dict(road_attrs),
        "ground_floor_pois": dict(poi_cnt),
    }


def audit_overture():
    if not os.path.exists(OVERTURE_PARQUET):
        return {"error": "Parquet cache missing"}
    con = duckdb.connect()
    p = OVERTURE_PARQUET
    rel = con.execute("SELECT release FROM read_parquet(?) LIMIT 1", [p]).fetchone()[0]
    counts = dict(con.execute("SELECT feature_type || ':' || subtype, count(*) FROM read_parquet(?) GROUP BY 1", [p]).fetchall())

    def cnt_where(cond):
        return con.execute("SELECT count(*) FROM read_parquet(?) WHERE feature_type='segment' AND " + cond, [p]).fetchone()[0]

    lrs = {
        "speed_limits_non_null": cnt_where("speed_limits_json IS NOT NULL AND speed_limits_json != 'null'"),
        "speed_limits_with_between": cnt_where("speed_limits_json LIKE '%\"between\":[%'"),
        "road_surface_non_null": cnt_where("road_surface_json IS NOT NULL AND road_surface_json != 'null'"),
        "road_surface_with_between": cnt_where("road_surface_json LIKE '%\"between\":[%'"),
        "width_rules_non_null": cnt_where("width_rules_json IS NOT NULL AND width_rules_json != 'null'"),
        "width_rules_with_between": cnt_where("width_rules_json LIKE '%\"between\":[%'"),
        "access_restrictions_non_null": cnt_where("access_restrictions_json IS NOT NULL AND access_restrictions_json != 'null'"),
        "access_restrictions_with_between": cnt_where("access_restrictions_json LIKE '%\"between\":[%'"),
        "segments_with_prohibited_transitions": cnt_where("prohibited_transitions_json IS NOT NULL AND prohibited_transitions_json != 'null'"),
    }
    con.close()
    return {"release": rel, "parquet_mb": round(os.path.getsize(p) / 1048576, 2), "counts": counts, "lrs_coverage": lrs}


def audit_bdot10k(bdot):
    bubd = bdot.load_layer("OT_BUBD_A")
    oipr = bdot.load_layer("OT_OIPR_P")
    ptlz = bdot.load_layer("OT_PTLZ_A")
    pttr = bdot.load_layer("OT_PTTR_A")
    ptut = bdot.load_layer("OT_PTUT_A")
    skjz = bdot.load_layer("OT_SKJZ_L")
    ptkm = bdot.load_layer("OT_PTKM_A")

    bubd_fobud = sum(1 for f in bubd if f["props"].get("funkcjaOgolnaBudynku"))
    bubd_storeys = sum(1 for f in bubd if f["props"].get("liczbaKondygnacji"))
    bubd_lokid = sum(1 for f in bubd if f["props"].get("lokalnyId"))
    oipr_monuments = sum(
        1 for f in oipr
        if "pomnik przyrody" in f["props"].get("pomnikPrzyrody", "").lower()
        and "niebędący" not in f["props"].get("pomnikPrzyrody", "").lower()
    )
    skjz_width = sum(1 for f in skjz if f["props"].get("szerokoscNawierzchni"))
    skjz_mat = sum(1 for f in skjz if f["props"].get("materialNawierzchni"))

    return {
        "OT_ADMS_A": bdot.mokotow_meta,
        "OT_BUBD_A": {"total": len(bubd), "with_FOBUD": bubd_fobud, "with_storeys": bubd_storeys, "with_lokalnyId": bubd_lokid},
        "OT_OIPR_P": {"total": len(oipr), "natural_monuments": oipr_monuments},
        "OT_PTLZ_A": len(ptlz),
        "OT_PTTR_A": len(pttr),
        "OT_PTUT_A": len(ptut),
        "OT_SKJZ_L": {"total": len(skjz), "with_width": skjz_width, "with_surface": skjz_mat},
        "OT_PTKM_A": len(ptkm),
    }


def main():
    bdot = BDOT10kSource()
    report = {
        "bdot10k": audit_bdot10k(bdot),
        "osm": audit_osm(bdot),
        "overture": audit_overture(),
    }
    out_path = os.path.join(OUT_DIR, "source_audit_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
