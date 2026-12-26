"""
CityGML 3.0 CityFurniture layer builder (frn:) — Domain-Master: OpenStreetMap!
  - Sources ZTM transit stops EXCLUSIVELY from OpenStreetMap (`highway=bus_stop`,
    `railway=tram_stop`, `public_transport=platform`, strictly excluding `proposed`,
    `construction`, `disused`, `abandoned`, `razed`).
  - Clusters closely located stop poles & platforms/shelters belonging to the same ZTM stop
    within an 8.0 m radius matching `name` or `ref` (ZTM pole number), merging full OSM
    attributes (`name`, `ref`, `network`, `shelter`, `bench`, `bin`, `tactile_paving`, `lit`).
  - Orients each LoD2 transit shelter strictly parallel to the tangent of the nearest active
    OSM tram track (for tram stops) or nearest roadway lane (for bus stops), with the open
    front (+Z in shelter local space) facing directly toward the track/roadway!
  - Preserves the 5 real operating Metro M1 stations (0 planned/proposed stations!).
"""
import math

from shapely.geometry import Point

from pipeline.config import Z_REF
from pipeline.geo_utils import tangent_azimuth_at_point


def _find_nearest_corridor_and_orient(pt, stop_mode, transport_layer):
    """
    Find nearest active OSM tram track (if stop_mode == 'tram') or BDOT10k road lane (if bus),
    compute tangent rot_y, and orient the shelter front (+Z local -> (sin(rot_y), -cos(rot_y)) in EN)
    directly toward the track/roadway!
    """
    if stop_mode == "tram":
        order = [
            (transport_layer.get("tram_corridor_tree"), transport_layer.get("tram_corridor_geoms"), "OSM_TRAM_TRACK"),
            (transport_layer.get("road_corridor_tree"), transport_layer.get("road_corridor_geoms"), "OT_SKJZ_L"),
        ]
    else:
        order = [
            (transport_layer.get("road_corridor_tree"), transport_layer.get("road_corridor_geoms"), "OT_SKJZ_L"),
            (transport_layer.get("tram_corridor_tree"), transport_layer.get("tram_corridor_geoms"), "OSM_TRAM_TRACK"),
        ]

    best_line, best_type, best_d = None, "OT_SKJZ_L", 1e9
    for tree, geoms, ctype in order:
        if tree is None or not geoms:
            continue
        cands = tree.query(pt.buffer(40.0))
        for ci in cands:
            g = geoms[int(ci)]
            d = g.distance(pt)
            if d < best_d:
                best_d = d
                best_line = g
                best_type = ctype
        if best_line is not None:
            break

    if best_line is None:
        return 0.0, 0.0, "none"

    rot_y, az_deg = tangent_azimuth_at_point(best_line, pt)
    # Orient front of shelter (+Z in Three.js -> (sin(rot_y), -cos(rot_y)) in (E, N)) toward track/road!
    q_pt = best_line.interpolate(best_line.project(pt))
    vx, vy = q_pt.x - pt.x, q_pt.y - pt.y
    if math.hypot(vx, vy) > 0.05:
        front_e, front_n = math.sin(rot_y), -math.cos(rot_y)
        if vx * front_e + vy * front_n < 0.0:
            rot_y = (rot_y + math.pi) % (2.0 * math.pi)
            az_deg = round((az_deg + 180.0) % 360.0, 1)
    return rot_y, az_deg, best_type


def _norm_key(s):
    return (s or "").strip().lower()


def _cluster_osm_stops(osm_stops_in_mok):
    """
    Cluster closely located OSM pole + platform/shelter elements (radius <= 8.0 m)
    that share matching `name` or `ref` (ZTM pole number), merging all attributes cleanly.
    """
    clusters = []
    for rec in osm_stops_in_mok:
        t = rec["tags"]
        nm_k = _norm_key(t.get("name"))
        ref_k = _norm_key(t.get("ref"))
        e, n = rec["e"], rec["n"]

        matched_cl = None
        best_d = 8.01
        for cl in clusters:
            d = math.hypot(e - cl["e"], n - cl["n"])
            if d > 8.0 or d >= best_d:
                continue
            same_name = bool(nm_k and cl["nm_k"] and nm_k == cl["nm_k"])
            same_ref = bool(ref_k and cl["ref_k"] and ref_k == cl["ref_k"])
            if same_name or same_ref or (not nm_k and not ref_k):
                best_d = d
                matched_cl = cl

        if matched_cl is None:
            clusters.append({
                "e": e, "n": n, "nm_k": nm_k, "ref_k": ref_k, "members": [rec],
            })
        else:
            matched_cl["members"].append(rec)
            # Re-center on pole/bus_stop/tram_stop if available, else mean
            poles = [m for m in matched_cl["members"] if m["tags"].get("highway") == "bus_stop" or m["tags"].get("railway") == "tram_stop"]
            use_m = poles if poles else matched_cl["members"]
            matched_cl["e"] = sum(m["e"] for m in use_m) / len(use_m)
            matched_cl["n"] = sum(m["n"] for m in use_m) / len(use_m)
            if not matched_cl["nm_k"] and nm_k:
                matched_cl["nm_k"] = nm_k
            if not matched_cl["ref_k"] and ref_k:
                matched_cl["ref_k"] = ref_k

    return clusters


def build_city_furniture_layer(bdot, dem, osm, transport_layer, center_e, center_n):
    # Filter OSM stops strictly to Mokotow OT_ADMS_A (already excludes proposed/construction/disused!)
    in_mok = [
        s for s in osm.stops
        if bdot.prep_mokotow.contains(s["geom"])
        and (
            s["tags"].get("highway") == "bus_stop"
            or s["tags"].get("railway") == "tram_stop"
            or s["tags"].get("public_transport") == "platform"
        )
    ]
    clusters = _cluster_osm_stops(in_mok)
    stops_records = []

    for idx, cl in enumerate(clusters, start=1):
        e, n = cl["e"], cl["n"]
        pt = Point(e, n)
        z = round(dem.sample_nmt(e, n), 2)

        # Merge OSM ZTM attributes across clustered pole + platform members
        merged = {}
        is_tram = False
        is_bus = False
        for m in cl["members"]:
            t = m["tags"]
            if t.get("railway") == "tram_stop" or t.get("tram") == "yes":
                is_tram = True
            if t.get("highway") == "bus_stop" or t.get("bus") == "yes":
                is_bus = True
            for k in ("name", "ref", "network", "operator", "public_transport", "shelter", "bench", "bin", "tactile_paving", "lit"):
                v = t.get(k)
                if v and (k not in merged or (k == "shelter" and v.lower() == "yes")):
                    merged[k] = v

        stop_mode = "tram" if is_tram else "bus"
        name = merged.get("name") or f"Przystanek ZTM #{idx}"
        ref = merged.get("ref", "")
        network = merged.get("network") or merged.get("operator") or "ZTM Warszawa"
        pt_tag = merged.get("public_transport") or ("tram_stop" if is_tram else "bus_stop")
        shelter_raw = (merged.get("shelter") or "").lower()
        bench = (merged.get("bench") or "").lower()
        bin_tag = (merged.get("bin") or "").lower()
        tactile = (merged.get("tactile_paving") or "").lower()
        lit = (merged.get("lit") or "").lower()

        has_shelter = (shelter_raw == "yes") or (shelter_raw != "no" and (is_tram or bench == "yes"))
        shelter_label = shelter_raw if shelter_raw in ("yes", "no") else ("yes (est.)" if has_shelter else "no")

        rot_y, az_deg, nearest_corridor = _find_nearest_corridor_and_orient(pt, stop_mode, transport_layer)
        disp_name = f"{name} {ref}".strip() if (ref and ref not in name) else name
        kind_pl = "przystanek tramwajowy ZTM" if stop_mode == "tram" else "przystanek autobusowy ZTM"

        stops_records.append({
            "id": f"FRN_STOP_{idx:04d}",
            "name": disp_name,
            "kind": kind_pl,
            "stop_mode": stop_mode,
            "ref": ref,
            "network": network,
            "public_transport": pt_tag,
            "shelter": shelter_label,
            "has_shelter": 1 if has_shelter else 0,
            "bench": bench or "—",
            "bin": bin_tag or "—",
            "tactile_paving": tactile or "—",
            "lit": lit or "—",
            "clustered_osm_count": len(cl["members"]),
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
            "osm_raw_stops_in_mokotow": len(in_mok),
            "transit_stops": len(stops_records),
            "tram_stops": sum(1 for s in stops_records if s["stop_mode"] == "tram"),
            "bus_stops": sum(1 for s in stops_records if s["stop_mode"] == "bus"),
            "stops_with_shelter": sum(s["has_shelter"] for s in stops_records),
            "stops_with_ref": sum(1 for s in stops_records if s["ref"]),
            "metro_stations_active": len(metro_records),
            "osm_planned_rejected": osm.rejected_planned_count,
        },
    }
