"""
CityGML 3.0 CityFurniture layer builder (frn:) — Domain-Master: OpenStreetMap!
  1. Real Extruded OSM Transit Platform Polygons (`public_transport=platform`, `railway=platform`,
     `highway=platform` closed rings inside Mokotow OT_ADMS_A):
       - Extruded as 0.30 m tall 3D solids from `NMT + 0.09 m` to `NMT + 0.39 m` (using smooth
         corridor grade where adjacent to smoothed tram/rail tracks!).
       - Exported as `frn:CityFurniture` (`transitPlatform`, LoD2 MultiSurface: top deck + curb walls).
  2. ZTM Transit Stops EXCLUSIVELY from OpenStreetMap (`highway=bus_stop`, `railway=tram_stop`,
     `public_transport=platform`, strictly excluding `proposed`, `construction`, `disused`, `abandoned`, `razed`):
       - Clustered within 8.0 m radius matching `name` or `ref` (ZTM pole number), merging full OSM
         attributes (`name`, `ref`, `network`, `shelter`, `bench`, `bin`, `tactile_paving`, `lit`).
       - Oriented strictly parallel to the tangent of the nearest active OSM tram track (tram stops)
         or nearest roadway lane (bus stops), with open front facing directly toward the track/road!
       - Stops located on (or within 4.0 m of) a real OSM platform polygon sit DIRECTLY on the
         extruded platform surface (`NMT + 0.39 m`) with `has_synthetic_pad = 0` (no artificial box pad!).
  3. Real operating Metro M1 stations ONLY (5 stations in Mokotow, 0 planned/proposed).
"""
import math

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points
from shapely.strtree import STRtree

from pipeline.config import (
    Z_OFF_PLATFORM_BASE,
    Z_OFF_PLATFORM_HEIGHT,
    Z_OFF_PLATFORM_TOP,
    Z_REF,
)
from pipeline.geo_utils import (
    iter_polygons,
    orient_ccw_ring,
    sample_polyline_profile_z,
    tangent_azimuth_at_point,
    triangulate_polygon_to_tris_2d,
)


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
            clusters.append({"e": e, "n": n, "nm_k": nm_k, "ref_k": ref_k, "members": [rec]})
        else:
            matched_cl["members"].append(rec)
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
    # ------------------------------------------------------------------
    # 1. Real Extruded OSM Transit Platform Polygons (0.30 m tall: NMT + 0.09 m -> +0.39 m)
    # ------------------------------------------------------------------
    sm_tracks = transport_layer.get("smoothed_track_profiles") or []
    sm_track_lines = [LineString(pts) for pts, _ in sm_tracks]
    sm_track_tree = STRtree(sm_track_lines) if sm_track_lines else None

    def _sample_platform_grade(e, n):
        if sm_track_tree is not None:
            pt = Point(e, n)
            cands = sm_track_tree.query(pt.buffer(12.0))
            best_d, best_idx = 1e9, -1
            for ci in cands:
                d = sm_track_lines[int(ci)].distance(pt)
                if d < best_d:
                    best_d, best_idx = d, int(ci)
            if best_idx >= 0 and best_d <= 12.0:
                pts_t, z_t = sm_tracks[best_idx]
                return sample_polyline_profile_z(pts_t, z_t, e, n)
        return dem.sample_nmt(e, n)

    platform_records = []
    plat_top_chunks, plat_top_ids, plat_wall_chunks = [], [], []

    for pp in getattr(osm, "platform_polys", []):
        g = pp["geom"]
        if not bdot.prep_mokotow.intersects(g):
            continue
        cl = g if bdot.prep_mokotow.contains(g) else g.intersection(bdot.mokotow_poly)
        t = pp["tags"]
        p_mode = "tram" if (t.get("tram") == "yes" or (t.get("railway") == "platform" and t.get("train") != "yes")) else (
            "rail" if t.get("train") == "yes" else "bus"
        )
        p_name = t.get("name") or (
            "Peron tramwajowy (OSM)" if p_mode == "tram" else ("Peron kolejowy (OSM)" if p_mode == "rail" else "Peron autobusowy (OSM)")
        )
        for poly in iter_polygons(cl, 4.0):
            ext_ccw = orient_ccw_ring(poly.exterior.coords)
            if len(ext_ccw) < 3:
                continue
            tris_2d = triangulate_polygon_to_tris_2d(poly, densify_step=8.0)
            if not tris_2d:
                continue

            p_idx = len(platform_records)
            c_pt = poly.centroid
            z_base_c = _sample_platform_grade(c_pt.x, c_pt.y)
            z0 = round(z_base_c + Z_OFF_PLATFORM_BASE, 2)
            z1 = round(z_base_c + Z_OFF_PLATFORM_TOP, 2)

            # Top paving deck triangles at NMT + 0.39 m (sampled smoothly per vertex along corridor grade!)
            t_arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
            for ti, (pa, pb, pc) in enumerate(tris_2d):
                k = ti * 3
                t_arr[k] = (pa[0] - center_e, _sample_platform_grade(pa[0], pa[1]) + Z_OFF_PLATFORM_TOP - Z_REF, -(pa[1] - center_n))
                t_arr[k + 1] = (pc[0] - center_e, _sample_platform_grade(pc[0], pc[1]) + Z_OFF_PLATFORM_TOP - Z_REF, -(pc[1] - center_n))
                t_arr[k + 2] = (pb[0] - center_e, _sample_platform_grade(pb[0], pb[1]) + Z_OFF_PLATFORM_TOP - Z_REF, -(pb[1] - center_n))
            plat_top_chunks.append(t_arr)
            plat_top_ids.append(np.full(len(tris_2d), p_idx, dtype=np.uint32))

            # Extruded 0.30 m curb side walls around exterior ring (NMT + 0.09 m -> +0.39 m)
            m = len(ext_ccw)
            w_arr = np.empty((m * 6, 3), dtype=np.float32)
            ext_z0 = [_sample_platform_grade(e, n) + Z_OFF_PLATFORM_BASE for e, n in ext_ccw]
            ext_z1 = [zb + Z_OFF_PLATFORM_HEIGHT for zb in ext_z0]
            for i in range(m):
                ea, na = ext_ccw[i]
                eb, nb = ext_ccw[(i + 1) % m]
                xa, za = ea - center_e, -(na - center_n)
                xb, zb = eb - center_e, -(nb - center_n)
                ya0, ya1 = ext_z0[i] - Z_REF, ext_z1[i] - Z_REF
                yb0, yb1 = ext_z0[(i + 1) % m] - Z_REF, ext_z1[(i + 1) % m] - Z_REF
                k = i * 6
                w_arr[k] = (xa, ya0, za); w_arr[k + 1] = (xb, yb0, zb); w_arr[k + 2] = (xb, yb1, zb)
                w_arr[k + 3] = (xa, ya0, za); w_arr[k + 4] = (xb, yb1, zb); w_arr[k + 5] = (xa, ya1, za)
            plat_wall_chunks.append(w_arr)

            platform_records.append({
                "id": f"FRN_PLAT_{p_idx+1:04d}",
                "osm_id": pp["osm_id"],
                "name": p_name,
                "mode": p_mode,
                "ref": t.get("ref", ""),
                "surface": t.get("surface", "paving_stones"),
                "tactile_paving": t.get("tactile_paving", ""),
                "lit": t.get("lit", ""),
                "area": round(poly.area, 1),
                "z0": z0, "z1": z1,
                "e": round(c_pt.x, 1), "n": round(c_pt.y, 1),
                "poly": poly, "ext": ext_ccw,
                "ext_z0": [round(v, 2) for v in ext_z0],
                "ext_z1": [round(v, 2) for v in ext_z1],
            })

    plat_poly_tree = STRtree([p["poly"] for p in platform_records]) if platform_records else None

    # ------------------------------------------------------------------
    # 2. ZTM Transit Stops (OSM Master, clustered <= 8 m by name/ref)
    #    Seated DIRECTLY on real OSM extruded platform surface (+0.39 m) when matched!
    # ------------------------------------------------------------------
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
    stops_on_osm_platform = 0

    for idx, cl in enumerate(clusters, start=1):
        e, n = cl["e"], cl["n"]
        pt = Point(e, n)

        merged = {}
        is_tram = False
        for m in cl["members"]:
            t = m["tags"]
            if t.get("railway") == "tram_stop" or t.get("tram") == "yes":
                is_tram = True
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

        # Check if stop rests on (or within 4.0 m of) a real OSM closed platform polygon!
        matched_plat = None
        if plat_poly_tree is not None:
            best_pd = 4.01
            for pi in plat_poly_tree.query(pt.buffer(4.0)):
                prec = platform_records[int(pi)]
                pd = prec["poly"].distance(pt)
                if pd < best_pd:
                    best_pd = pd
                    matched_plat = prec

        if matched_plat is not None:
            stops_on_osm_platform += 1
            if not matched_plat["poly"].contains(pt):
                _, snap_pt = nearest_points(pt, matched_plat["poly"])
                e, n = snap_pt.x, snap_pt.y
                pt = Point(e, n)
            z_seat = round(_sample_platform_grade(e, n) + Z_OFF_PLATFORM_TOP, 2)
            has_synthetic_pad = 0
            plat_id = matched_plat["id"]
        else:
            z_seat = round(dem.sample_nmt(e, n), 2)
            has_synthetic_pad = 1
            plat_id = ""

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
            "has_synthetic_pad": has_synthetic_pad,
            "platform_id": plat_id,
            "bench": bench or "—",
            "bin": bin_tag or "—",
            "tactile_paving": tactile or "—",
            "lit": lit or "—",
            "clustered_osm_count": len(cl["members"]),
            "rot_y": round(rot_y, 4),
            "az_deg": az_deg,
            "corridor": nearest_corridor,
            "pos": [round(e - center_e, 2), round(z_seat - Z_REF, 2), round(-(n - center_n), 2)],
            "e": round(e, 1), "n": round(n, 1), "z": z_seat,
        })

    # Real operating Metro M1 stations ONLY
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
        "platforms": platform_records,
        "plat_top_pos": np.concatenate(plat_top_chunks, axis=0) if plat_top_chunks else np.zeros((0, 3), dtype=np.float32),
        "plat_top_ids": np.concatenate(plat_top_ids, axis=0) if plat_top_ids else np.zeros((0,), dtype=np.uint32),
        "plat_wall_pos": np.concatenate(plat_wall_chunks, axis=0) if plat_wall_chunks else np.zeros((0, 3), dtype=np.float32),
        "stops": stops_records,
        "metro": metro_records,
        "stats": {
            "osm_platforms": len(platform_records),
            "osm_tram_platforms": sum(1 for p in platform_records if p["mode"] == "tram"),
            "osm_raw_stops_in_mokotow": len(in_mok),
            "transit_stops": len(stops_records),
            "tram_stops": sum(1 for s in stops_records if s["stop_mode"] == "tram"),
            "bus_stops": sum(1 for s in stops_records if s["stop_mode"] == "bus"),
            "stops_on_osm_platform": stops_on_osm_platform,
            "stops_with_shelter": sum(s["has_shelter"] for s in stops_records),
            "stops_with_ref": sum(1 for s in stops_records if s["ref"]),
            "metro_stations_active": len(metro_records),
            "osm_planned_rejected": osm.rejected_planned_count,
        },
    }
