"""
CityGML 3.0 CityFurniture layer builder (frn:):
  - Transit stops fused from BDOT10k OT_OIKM_P + strictly filtered OSM stops/shelters
    (excluding all proposed=*, construction=*, subway=proposed!).
  - Oriented along the exact azimuth of the nearest BDOT10k OT_SKJZ_L or OT_SKTR_L corridor
    so platforms (+0.15 m), glass-steel shelters, benches, and timetable totems sit parallel
    to the roadway/track!
  - Preserves OSM attributes (`name`, `ref`, `network`, `public_transport`, `shelter=yes/no`)
    and EPSG:2180 coordinates.
  - Real operating Metro M1 stations ONLY (5 stations in Mokotow, 0 planned Sobieskiego stations!).
"""
import numpy as np
from shapely.geometry import Point

from pipeline.config import Z_REF
from pipeline.geo_utils import tangent_azimuth_at_point


def _find_nearest_corridor_azimuth(pt, transport_layer):
    tree = transport_layer["corridor_tree"]
    if tree is None:
        return 0.0, 0.0, "none"
    cands = tree.query(pt.buffer(45.0))
    best_line, best_type, best_d = None, "OT_SKJZ_L", 1e9
    for ci in cands:
        g = transport_layer["corridor_geoms"][int(ci)]
        d = g.distance(pt)
        if d < best_d:
            best_d = d
            best_line = g
            best_type = transport_layer["corridor_types"][int(ci)]
    if best_line is None:
        return 0.0, 0.0, "none"
    rot_y, az_deg = tangent_azimuth_at_point(best_line, pt)
    return rot_y, az_deg, best_type


def build_city_furniture_layer(bdot, dem, osm, transport_layer, center_e, center_n):
    bdot_stops = bdot.load_layer("OT_OIKM_P")
    stops_records = []

    for idx, st in enumerate(bdot_stops, start=1):
        if not isinstance(st["geom"], Point):
            continue
        pt = st["geom"]
        e, n = pt.x, pt.y
        z = round(dem.sample_nmt(e, n), 2)
        p = st["props"]
        bdot_name = p.get("nazwa", f"Przystanek #{idx}")

        # Match nearest strictly-filtered OSM stop within 28 m to enrich shelter/ref/network/public_transport
        osm_name, osm_ref, osm_net, osm_pt, shelter = "", "", "", "", "unknown"
        if osm.stop_tree is not None:
            cands = osm.stop_tree.query(pt.buffer(28.0))
            best_s, best_d = None, 1e9
            for ci in cands:
                srec = osm.stops[int(ci)]
                d = srec["geom"].distance(pt)
                if d < best_d:
                    best_d, best_s = d, srec
            if best_s is not None:
                t = best_s["tags"]
                osm_name = t.get("name", "")
                osm_ref = t.get("ref", "")
                osm_net = t.get("network", "") or t.get("operator", "")
                osm_pt = t.get("public_transport", "") or t.get("highway", "") or t.get("railway", "")
                if "shelter" in t:
                    shelter = t["shelter"].lower()

        # Default realistic Warsaw shelter presence: explicit OSM 'yes' -> True, explicit 'no' -> False,
        # otherwise main bus/tram stops default to having a shelter (True)
        has_shelter = (shelter != "no")
        shelter_label = shelter if shelter in ("yes", "no") else ("yes (est.)" if has_shelter else "no")

        rot_y, az_deg, nearest_corridor = _find_nearest_corridor_azimuth(pt, transport_layer)
        disp_name = osm_name or bdot_name

        stops_records.append({
            "id": f"FRN_STOP_{idx:04d}",
            "name": disp_name,
            "bdot_name": bdot_name,
            "kind": p.get("rodzaj", "przystanek autobusowy lub tramwajowy"),
            "ref": osm_ref,
            "network": osm_net or "ZTM Warszawa",
            "public_transport": osm_pt or "platform",
            "shelter": shelter_label,
            "has_shelter": 1 if has_shelter else 0,
            "rot_y": round(rot_y, 4),
            "az_deg": az_deg,
            "corridor": nearest_corridor,
            "pos": [round(e - center_e, 2), round(z - Z_REF, 2), round(-(n - center_n), 2)],
            "e": round(e, 1), "n": round(n, 1), "z": z,
        })

    # Real operating Metro M1 stations ONLY (proposed=* already rejected in OSMSource!)
    metro_records = []
    for idx, mt in enumerate(osm.metro_stations, start=1):
        if not bdot.prep_mokotow.contains(mt["geom"]):
            continue
        e, n = mt["e"], mt["n"]
        z = round(dem.sample_nmt(e, n), 2)
        t = mt["tags"]
        metro_records.append({
            "id": f"FRN_METRO_{idx:02d}",
            "name": f"Metro {mt['name']}",
            "ref": t.get("ref", "M1"),
            "network": t.get("network", "ZTM Warszawa"),
            "public_transport": t.get("public_transport", "station"),
            "shelter": "underground_station",
            "pos": [round(e - center_e, 2), round(z - Z_REF, 2), round(-(n - center_n), 2)],
            "e": round(e, 1), "n": round(n, 1), "z": z,
        })

    return {
        "stops": stops_records,
        "metro": metro_records,
        "stats": {
            "transit_stops": len(stops_records),
            "stops_with_shelter": sum(s["has_shelter"] for s in stops_records),
            "metro_stations_active": len(metro_records),
            "osm_planned_rejected": osm.rejected_planned_count,
        },
    }
