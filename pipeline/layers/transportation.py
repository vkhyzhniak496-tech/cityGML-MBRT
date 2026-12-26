"""
CityGML 3.0 Transportation layer builder (tran:):
  1. Individual rail/tram/subway tracks (`tran:Railway` -> separate `tran:TrafficSpace` per track):
     OSM vector tracks (`railway=tram|rail|subway`, excluding proposed/construction) clipped to
     a 15m corridor around BDOT10k `OT_SKTR_L`, rendered as ballast/trackbed (+0.09 m),
     cross-tie sleepers (+0.105 m), and double standard-gauge steel rails (+0.12 m).
  2. Lane-level carriageways (`tran:Road` / `tran:Section` -> `tran:TrafficSpace` with granularity="lane"):
     BDOT10k `OT_SKJZ_L` trimmed at junctions, subdivided laterally into individual lanes
     using OSM `lanes`, `lanes:forward`, `lanes:backward`, `bus:lanes`/`psv:lanes`, `turn:lanes`,
     `cycleway` (+0.06 m, lane markings +0.072 m) + trimmed `tran:Intersection` hubs.
  3. Dedicated cycleways & footpaths (`OT_SKRP_L` + OSM `highway=cycleway`) at +0.045 m.
  4. Transport corridors, plazas (`OT_PTKM_A`, `OT_PTPL_A` at +0.03 m) and roadside green
     medians / junction islands (`OT_PTTR_A` intersecting `OT_PTKM_A`/road corridor at +0.036 m)
     encoded as `tran:AuxiliaryTrafficArea`.
"""
import collections
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from shapely.strtree import STRtree

from pipeline.config import (
    Z_OFF_BUS_LANE,
    Z_OFF_INTERSECTION,
    Z_OFF_LANE_MARK,
    Z_OFF_MEDIAN,
    Z_OFF_PTKM,
    Z_OFF_RAILS,
    Z_OFF_SKDR_CYCLE,
    Z_OFF_SKJZ_ROAD,
    Z_OFF_SKTR_TRACK,
    Z_OFF_SLEEPERS,
    Z_REF,
)
from pipeline.geo_utils import (
    compute_polyline_normals,
    fit_junction_plane,
    iter_lines,
    iter_polygons,
    line_dir_unit,
    offset_strip,
    orient_ccw_ring,
    parse_iso_dt,
    polyline_to_ribbon_strips,
    sample_polyline_profile_z,
    smooth_profile_gaussian_1d,
    triangulate_polygon_to_tris_2d,
)


def _fallback_width(klasa, lanes_n):
    if lanes_n and lanes_n >= 1:
        return max(3.6, lanes_n * 3.15)
    k = klasa.lower()
    if "ekspresowa" in k or "autostrada" in k:
        return 11.5
    if "przyśpieszonego" in k or "przyspieszonego" in k:
        return 9.5
    if "główna" in k:
        return 8.5
    if "zbiorcza" in k:
        return 7.0
    if "lokalna" in k:
        return 5.5
    return 4.2


def _road_class_code(klasa):
    k = klasa.lower()
    if "ekspresowa" in k or "przyśpieszonego" in k or "przyspieszonego" in k:
        return 0
    if "główna" in k:
        return 1
    if "zbiorcza" in k:
        return 2
    if "lokalna" in k:
        return 3
    return 4


def _enrich_road_from_osm(line, props, osm):
    bdot_ver = props.get("koniecWersjiObiektu") or props.get("wersja") or props.get("poczatekWersjiObiektu") or ""
    bdot_dt = parse_iso_dt(bdot_ver)
    cecha, n1, n2 = props.get("ulicaCecha", ""), props.get("ulicaNazwa1", ""), props.get("ulicaNazwa2", "")
    bdot_street = " ".join(x for x in [cecha, n2, n1] if x).strip()
    bdot_mat = props.get("materialNawierzchni", "")
    bdot_w = props.get("szerokoscNawierzchni", "")

    res = {
        "street": bdot_street or "Droga wewnętrzna / dojazdowa",
        "material": bdot_mat or "masa bitumiczna",
        "width_bdot": float(bdot_w) if bdot_w else None,
        "lanes": "", "lanes_fwd": "", "lanes_bwd": "",
        "bus_lanes": "", "turn_lanes": "", "cycleway_tag": "",
        "oneway": "", "maxspeed": "",
        "bdot_version": bdot_ver,
        "osm_way_id": "", "osm_timestamp": "", "osm_newer": False, "osm_applied": "",
    }
    if osm.road_tree is None:
        return res

    mid = line.interpolate(0.5, normalized=True)
    cands = osm.road_tree.query(mid.buffer(15.0))
    if len(cands) == 0:
        return res

    u_b = line_dir_unit(line)
    best, best_sc = None, 1e9
    for ci in cands:
        rec = osm.roads[int(ci)]
        d = rec["geom"].distance(mid)
        if d > 14.0:
            continue
        u_o = line_dir_unit(rec["geom"])
        cos_a = abs(u_b[0] * u_o[0] + u_b[1] * u_o[1])
        if cos_a < 0.72 and line.length > 10.0:
            continue
        nm_o = rec["tags"].get("name", "").lower()
        pen = 0.0 if (n1 and n1.lower() in nm_o) else 4.0
        sc = d + pen + (1.0 - cos_a) * 6.0
        if sc < best_sc:
            best_sc, best = sc, rec

    if best is None:
        return res

    tags = best["tags"]
    osm_dt = best["dt"]
    osm_newer = bool(osm_dt and bdot_dt and osm_dt > bdot_dt)
    res["osm_way_id"] = best["osm_id"]
    res["osm_timestamp"] = best["timestamp"]
    res["osm_newer"] = osm_newer
    u_osm = line_dir_unit(best["geom"])
    res["osm_dir_unit"] = (-u_osm[0], -u_osm[1]) if tags.get("oneway") == "-1" else u_osm

    applied = []
    bus_val = (
        tags.get("bus:lanes") or tags.get("bus:lanes:forward") or tags.get("bus:lanes:backward")
        or tags.get("psv:lanes") or tags.get("psv:lanes:forward") or tags.get("psv:lanes:backward")
        or tags.get("busway") or tags.get("busway:right") or tags.get("busway:left")
        or tags.get("lanes:bus") or tags.get("lanes:psv") or ""
    )
    turn_val = tags.get("turn:lanes") or tags.get("turn:lanes:forward") or tags.get("turn:lanes:backward") or ""
    cyc_val = tags.get("cycleway") or tags.get("cycleway:right") or tags.get("cycleway:left") or tags.get("cycleway:both") or ""

    for k, v in [
        ("lanes", tags.get("lanes", "")),
        ("lanes_fwd", tags.get("lanes:forward", "")),
        ("lanes_bwd", tags.get("lanes:backward", "")),
        ("bus_lanes", bus_val),
        ("turn_lanes", turn_val),
        ("cycleway_tag", cyc_val if cyc_val in ("lane", "track", "shared_lane", "opposite_lane") else ""),
        ("oneway", tags.get("oneway", "")),
        ("maxspeed", tags.get("maxspeed", "")),
    ]:
        if v:
            res[k] = v
            applied.append(f"{k}(missing)")

    if tags.get("name") and (not bdot_street or osm_newer):
        res["street"] = tags["name"]
        applied.append("street(newer)" if bdot_street else "street(missing)")
    if tags.get("surface") and (not bdot_mat or osm_newer):
        res["material"] = tags["surface"]
        applied.append("surface(newer)" if bdot_mat else "surface(missing)")
    res["osm_applied"] = ", ".join(applied)
    return res


def _parse_lane_plan(seg):
    """
    Determine exact lane count, per-lane function ('drivingLane'|'busLane'|'cycleLane'),
    per-lane direction ('forwards'|'backwards'|'both'), and turn indication from OSM tags + width.
    """
    n_lanes = 0
    if seg["lanes"] and str(seg["lanes"]).isdigit():
        n_lanes = int(seg["lanes"])
    elif seg["lanes_fwd"].isdigit() or seg["lanes_bwd"].isdigit():
        n_lanes = (int(seg["lanes_fwd"]) if seg["lanes_fwd"].isdigit() else 0) + (int(seg["lanes_bwd"]) if seg["lanes_bwd"].isdigit() else 0)

    if n_lanes <= 0:
        # Derive from authoritative BDOT10k carriageway width
        w = seg["width_m"]
        if w >= 11.5:
            n_lanes = 4
        elif w >= 8.4:
            n_lanes = 3
        elif w >= 5.2:
            n_lanes = 2
        else:
            n_lanes = 1
    n_lanes = max(1, min(6, n_lanes))

    # Parse pipe-delimited bus:lanes / psv:lanes & turn:lanes
    bus_toks = [x.strip().lower() for x in seg["bus_lanes"].split("|")] if "|" in seg["bus_lanes"] else []
    turn_toks = [x.strip() for x in seg["turn_lanes"].split("|")] if "|" in seg["turn_lanes"] else []

    oneway = seg["oneway"] == "yes"
    n_fwd = int(seg["lanes_fwd"]) if seg["lanes_fwd"].isdigit() else (n_lanes if oneway else (n_lanes + 1) // 2)

    lanes = []
    for li in range(n_lanes):
        is_bus = False
        if li < len(bus_toks) and bus_toks[li] in ("designated", "only", "lane"):
            is_bus = True
        elif seg["bus_lanes"] and not bus_toks and li == n_lanes - 1:
            # e.g. busway=lane or lanes:psv=1 -> outer right lane is bus lane
            is_bus = True

        turn = turn_toks[li] if li < len(turn_toks) else ""
        is_turn_pocket = bool(turn and any(k in turn.lower() for k in ("left", "right")) and "through" not in turn.lower())
        if oneway:
            direction = "forwards"
        elif n_lanes == 1:
            direction = "both"
        else:
            direction = "forwards" if li < n_fwd else "backwards"

        lanes.append({
            "index": li,
            "func": "busLane" if is_bus else ("turnLane" if is_turn_pocket else "drivingLane"),
            "is_bus": is_bus,
            "is_turn": is_turn_pocket,
            "direction": direction,
            "turn": turn,
        })
    return lanes


def _trim_road_network(raw_segs):
    """Snap endpoints, trim road ribbons back from junctions, and build tran:Intersection aprons."""
    SNAP = 0.75

    def snap_key(pt):
        return (int(round(pt[0] / SNAP)), int(round(pt[1] / SNAP)))

    node_coords = {}
    node_branches = collections.defaultdict(list)
    for idx, seg in enumerate(raw_segs):
        coords = list(seg["line"].coords)
        if len(coords) < 2:
            continue
        p0, pn = coords[0], coords[1]
        pp, p1 = coords[-2], coords[-1]
        k0, k1 = snap_key(p0), snap_key(p1)
        node_coords.setdefault(k0, p0)
        node_coords.setdefault(k1, p1)
        d0 = math.hypot(pn[0] - p0[0], pn[1] - p0[1]) or 1.0
        d1 = math.hypot(pp[0] - p1[0], pp[1] - p1[1]) or 1.0
        node_branches[k0].append((idx, 0, ((pn[0] - p0[0]) / d0, (pn[1] - p0[1]) / d0), seg["half_w"]))
        node_branches[k1].append((idx, 1, ((pp[0] - p1[0]) / d1, (pp[1] - p1[1]) / d1), seg["half_w"]))

    trim_s = [0.0] * len(raw_segs)
    trim_e = [0.0] * len(raw_segs)
    junctions = {}

    for nkey, branches in node_branches.items():
        deg = len(branches)
        is_j = deg >= 3
        if deg == 2:
            (_, _, u0, w0), (_, _, u1, w1) = branches
            dot = max(-1.0, min(1.0, u0[0] * u1[0] + u0[1] * u1[1]))
            if dot > -0.88 or abs(w0 - w1) > 1.5:
                is_j = True
        if not is_j:
            continue
        max_w = max(b[3] for b in branches)
        junctions[nkey] = {"coord": node_coords[nkey], "branches": branches, "deg": deg}
        for (seg_idx, end_which, ui, wi) in branches:
            L = raw_segs[seg_idx]["line"].length
            req = wi * 0.5
            for (oidx, _, uj, wj) in branches:
                if oidx == seg_idx:
                    continue
                dot = max(-1.0, min(1.0, ui[0] * uj[0] + ui[1] * uj[1]))
                sin_t = math.sqrt(max(0.0, 1.0 - dot * dot))
                if sin_t > 0.28:
                    req = max(req, min((wj + wi * abs(dot)) / sin_t, max_w * 1.35))
                else:
                    req = max(req, max_w * 0.75)
            sb = min(req, L * 0.43, 14.0)
            if end_which == 0:
                trim_s[seg_idx] = max(trim_s[seg_idx], sb)
            else:
                trim_e[seg_idx] = max(trim_e[seg_idx], sb)

    j_ring_pts = collections.defaultdict(list)
    trimmed = []
    for idx, seg in enumerate(raw_segs):
        line = seg["line"]
        L = line.length
        ts, te = trim_s[idx], trim_e[idx]
        coords = list(line.coords)
        k0, k1 = snap_key(coords[0]), snap_key(coords[-1])
        hw = seg["half_w"]

        if k0 in junctions:
            vc = junctions[k0]["coord"]
            pt_t, pt_n = line.interpolate(min(ts, L * 0.47)), line.interpolate(min(ts + 0.5, L))
            dx, dy = pt_n.x - pt_t.x, pt_n.y - pt_t.y
            ln = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / ln, dx / ln
            for pe in ((pt_t.x + nx * hw, pt_t.y + ny * hw), (pt_t.x - nx * hw, pt_t.y - ny * hw)):
                j_ring_pts[k0].append((math.atan2(pe[1] - vc[1], pe[0] - vc[0]), pe))

        if k1 in junctions:
            vc = junctions[k1]["coord"]
            pt_t, pt_p = line.interpolate(max(0.0, L - min(te, L * 0.47))), line.interpolate(max(0.0, L - min(te + 0.5, L)))
            dx, dy = pt_t.x - pt_p.x, pt_t.y - pt_p.y
            ln = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / ln, dx / ln
            for pe in ((pt_t.x + nx * hw, pt_t.y + ny * hw), (pt_t.x - nx * hw, pt_t.y - ny * hw)):
                j_ring_pts[k1].append((math.atan2(pe[1] - vc[1], pe[0] - vc[0]), pe))

        if ts + te >= L - 0.6:
            continue
        sub = substring(line, ts, L - te)
        if sub.length < 0.6:
            continue
        s_out = dict(seg)
        s_out["trimmed_line"] = sub
        s_out["trim_s"] = round(ts, 1)
        s_out["trim_e"] = round(te, 1)
        trimmed.append(s_out)

    from shapely.geometry import Polygon
    intersections = []
    for j_idx, (nkey, jinfo) in enumerate(junctions.items(), start=1):
        ring_items = j_ring_pts.get(nkey, [])
        if len(ring_items) < 3:
            continue
        ring_items.sort(key=lambda x: x[0])
        jpoly = Polygon([p for _, p in ring_items])
        if not jpoly.is_valid:
            jpoly = jpoly.buffer(0)
        if jpoly.is_empty or jpoly.area < 2.0:
            continue
        streets = sorted({raw_segs[b[0]]["street"] for b in jinfo["branches"]})
        intersections.append({
            "gml_id": f"TRAN_INTER_{j_idx:04d}",
            "name": "Węzeł: " + " / ".join(streets[:3]),
            "streets": streets[:4],
            "degree": jinfo["deg"],
            "center": jinfo["coord"],
            "poly": jpoly,
        })
    return trimmed, intersections


def _pack_ribbon_tris(L_pts, R_pts, dem, z_off, center_e, center_n):
    n = min(len(L_pts), len(R_pts))
    if n < 2:
        return None
    arr = np.empty(((n - 1) * 6, 3), dtype=np.float32)
    for i in range(n - 1):
        l0, l1, r0, r1 = L_pts[i], L_pts[i + 1], R_pts[i], R_pts[i + 1]
        vl0 = (l0[0] - center_e, dem.sample_nmt(l0[0], l0[1]) + z_off - Z_REF, -(l0[1] - center_n))
        vl1 = (l1[0] - center_e, dem.sample_nmt(l1[0], l1[1]) + z_off - Z_REF, -(l1[1] - center_n))
        vr0 = (r0[0] - center_e, dem.sample_nmt(r0[0], r0[1]) + z_off - Z_REF, -(r0[1] - center_n))
        vr1 = (r1[0] - center_e, dem.sample_nmt(r1[0], r1[1]) + z_off - Z_REF, -(r1[1] - center_n))
        k = i * 6
        arr[k] = vl0; arr[k + 1] = vr0; arr[k + 2] = vr1
        arr[k + 3] = vl0; arr[k + 4] = vr1; arr[k + 5] = vl1
    return arr


def _pack_ribbon_tris_profile(L_pts, R_pts, z_profile, z_off, center_e, center_n):
    """Pack quad-strip ribbon using pre-smoothed longitudinal profile elevation z_profile[i] + z_off."""
    n = min(len(L_pts), len(R_pts), len(z_profile))
    if n < 2:
        return None
    arr = np.empty(((n - 1) * 6, 3), dtype=np.float32)
    for i in range(n - 1):
        l0, l1, r0, r1 = L_pts[i], L_pts[i + 1], R_pts[i], R_pts[i + 1]
        z0 = float(z_profile[i]) + z_off - Z_REF
        z1 = float(z_profile[i + 1]) + z_off - Z_REF
        vl0 = (l0[0] - center_e, z0, -(l0[1] - center_n))
        vl1 = (l1[0] - center_e, z1, -(l1[1] - center_n))
        vr0 = (r0[0] - center_e, z0, -(r0[1] - center_n))
        vr1 = (r1[0] - center_e, z1, -(r1[1] - center_n))
        k = i * 6
        arr[k] = vl0; arr[k + 1] = vr0; arr[k + 2] = vr1
        arr[k + 3] = vl0; arr[k + 4] = vr1; arr[k + 5] = vl1
    return arr


def _smooth_line_nmt(line, dem, sigma_m=12.0, densify_step=2.0, z_start_pin=None, z_end_pin=None):
    pts, normals = compute_polyline_normals(line, densify_step=densify_step)
    if len(pts) < 2:
        return pts, normals, np.zeros((len(pts),), dtype=np.float64)
    raw_z = [dem.sample_nmt(p[0], p[1]) for p in pts]
    sm_z = smooth_profile_gaussian_1d(pts, raw_z, sigma_m=sigma_m, z_start_pin=z_start_pin, z_end_pin=z_end_pin)
    return pts, normals, sm_z


def build_transportation_layer(bdot, dem, osm, center_e, center_n, overture=None):
    bdot_roads = bdot.load_layer("OT_SKJZ_L")
    bdot_trams = bdot.load_layer("OT_SKTR_L")
    bdot_ptkm = bdot.load_layer("OT_PTKM_A")
    bdot_ptpl = bdot.load_layer("OT_PTPL_A")
    bdot_pttr = bdot.load_layer("OT_PTTR_A")

    # ------------------------------------------------------------------
    # 1. Collect Active OSM Rail/Tram Tracks FIRST (independent geometry in OT_ADMS_A!)
    #    - Active OSM `railway=tram` / `railway=rail` ONLY (no proposed/construction/disused/abandoned/razed).
    #    - Builds 3.2 m corridor (+/- 1.6 m, cap_style=2) for geometric `difference` carving of roads.
    #    - Profile smoothing (1D Gaussian sigma=12m + shared intersection grade) is applied AFTER
    #      merged tran:Intersection grades are solved in Pass 2!
    # ------------------------------------------------------------------
    road_lines_for_az = []
    sktr_lines = []
    for tf in bdot_trams:
        for ln in iter_lines(tf["geom"], 1.0):
            sktr_lines.append((ln, tf["props"]))
            road_lines_for_az.append((ln, "OT_SKTR_L"))

    sktr_20m_union = unary_union([ln.buffer(20.0) for ln, _ in sktr_lines]) if sktr_lines else None
    raw_active_tracks = []
    active_osm_track_lines = []
    independent_osm_track_cnt = 0

    for orail in osm.rails:
        if orail["railway_type"] not in ("tram", "rail"):
            continue
        if orail["tags"].get("tunnel") == "yes":
            continue
        g = orail["geom"]
        if not bdot.prep_mokotow.intersects(g):
            continue
        cl = g if bdot.prep_mokotow.contains(g) else g.intersection(bdot.mokotow_poly)
        if cl.is_empty:
            continue
        rw_t = orail["railway_type"]
        nm = orail["tags"].get("name") or (
            "Nitka toru tramwajowego" if rw_t == "tram" else "Nitka toru kolejowego"
        )
        for ln in iter_lines(cl, 2.0):
            active_osm_track_lines.append(ln)
            road_lines_for_az.append((ln, "OSM_RAILWAY"))
            near_bdot = bool(sktr_20m_union is not None and sktr_20m_union.intersects(ln))
            if not near_bdot:
                independent_osm_track_cnt += 1
                src_lbl = "OSM active track (independent >20m from BDOT10k)"
            else:
                src_lbl = "OSM active track (OT_ADMS_A)"
            raw_active_tracks.append({
                "line": ln, "rw_type": rw_t, "name": nm, "src": src_lbl,
                "osm_id": orail["osm_id"], "ver": orail["timestamp"][:10],
            })

    # Build 3.2 m wide carving corridor (+/- 1.6 m, flat cap_style=2) around every active OSM track axis
    track_carve_polys = [ln.buffer(1.6, cap_style=2) for ln in active_osm_track_lines]
    track_carve_tree = STRtree(track_carve_polys) if track_carve_polys else None

    # ------------------------------------------------------------------
    # 2. OT_PTKM_A + OT_PTPL_A (Z + 0.03 m)
    # ------------------------------------------------------------------
    ptkm_chunks, ptkm_records, ptkm_polys = [], [], []
    for idx, f_km in enumerate(bdot_ptkm, start=1):
        for poly in iter_polygons(f_km["geom"], 5.0):
            ptkm_polys.append(poly)
            near_tr = bool(track_carve_tree is not None and len(track_carve_tree.query(poly)) > 0)
            tris_2d = triangulate_polygon_to_tris_2d(poly, densify_step=12.0 if near_tr else 35.0)
            if not tris_2d:
                continue
            arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
            for ti, (pa, pb, pc) in enumerate(tris_2d):
                k = ti * 3
                arr[k] = (pa[0] - center_e, dem.sample_nmt(pa[0], pa[1]) + Z_OFF_PTKM - Z_REF, -(pa[1] - center_n))
                arr[k + 1] = (pc[0] - center_e, dem.sample_nmt(pc[0], pc[1]) + Z_OFF_PTKM - Z_REF, -(pc[1] - center_n))
                arr[k + 2] = (pb[0] - center_e, dem.sample_nmt(pb[0], pb[1]) + Z_OFF_PTKM - Z_REF, -(pb[1] - center_n))
            ptkm_chunks.append(arr)
            ptkm_records.append({
                "id": f"TRAN_SQ_{len(ptkm_records)+1:04d}", "kind": "transport_corridor",
                "name": f"Teren komunikacyjny OT_PTKM_A #{idx}", "mat": "nawierzchnia drogowa",
                "poly": poly, "holes": len(poly.interiors),
            })

    for idx, f_pl in enumerate(bdot_ptpl, start=1):
        for poly in iter_polygons(f_pl["geom"], 10.0):
            tris_2d = triangulate_polygon_to_tris_2d(poly, densify_step=35.0)
            if not tris_2d:
                continue
            arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
            for ti, (pa, pb, pc) in enumerate(tris_2d):
                k = ti * 3
                arr[k] = (pa[0] - center_e, dem.sample_nmt(pa[0], pa[1]) + Z_OFF_PTKM - Z_REF, -(pa[1] - center_n))
                arr[k + 1] = (pc[0] - center_e, dem.sample_nmt(pc[0], pc[1]) + Z_OFF_PTKM - Z_REF, -(pc[1] - center_n))
                arr[k + 2] = (pb[0] - center_e, dem.sample_nmt(pb[0], pb[1]) + Z_OFF_PTKM - Z_REF, -(pb[1] - center_n))
            ptkm_chunks.append(arr)
            ptkm_records.append({
                "id": f"TRAN_SQ_{len(ptkm_records)+1:04d}", "kind": "plaza",
                "name": f"Plac utwardzony OT_PTPL_A #{idx}",
                "mat": f_pl["props"].get("materialNawierzchni", "masa bitumiczna"),
                "poly": poly, "holes": len(poly.interiors),
            })

    # ------------------------------------------------------------------
    # 3. Roadside greenery & median islands (tran:AuxiliaryTrafficArea, Z + 0.036 m)
    #    Intersections of OT_PTTR_A (grass) with OT_PTKM_A interior islands / 4m buffer,
    #    carved away from active 3.2 m track corridors!
    # ------------------------------------------------------------------
    median_chunks, median_records = [], []
    if ptkm_polys:
        ptkm_buf = unary_union(ptkm_polys).buffer(4.0)
        for idx, gf in enumerate(bdot_pttr, start=1):
            g_poly = gf["geom"]
            if not g_poly.intersects(ptkm_buf):
                continue
            inter_g = g_poly.intersection(ptkm_buf)
            if track_carve_tree is not None:
                mhits = track_carve_tree.query(inter_g)
                if len(mhits) > 0:
                    inter_g = inter_g.difference(unary_union([track_carve_polys[int(ci)] for ci in mhits]))
            for sub in iter_polygons(inter_g, 8.0):
                if sub.area > 6000.0:
                    continue
                tris_2d = triangulate_polygon_to_tris_2d(sub, densify_step=16.0)
                if not tris_2d:
                    continue
                arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
                for ti, (pa, pb, pc) in enumerate(tris_2d):
                    k = ti * 3
                    arr[k] = (pa[0] - center_e, dem.sample_nmt(pa[0], pa[1]) + Z_OFF_MEDIAN - Z_REF, -(pa[1] - center_n))
                    arr[k + 1] = (pc[0] - center_e, dem.sample_nmt(pc[0], pc[1]) + Z_OFF_MEDIAN - Z_REF, -(pc[1] - center_n))
                    arr[k + 2] = (pb[0] - center_e, dem.sample_nmt(pb[0], pb[1]) + Z_OFF_MEDIAN - Z_REF, -(pb[1] - center_n))
                median_chunks.append(arr)
                median_records.append({
                    "id": f"TRAN_MEDIAN_{len(median_records)+1:04d}",
                    "name": f"Pas dzielący / zieleń przyuliczna #{len(median_records)+1}",
                    "poly": sub,
                })

    # ------------------------------------------------------------------
    # 4. Roads (BDOT10k OT_SKJZ_L) densified to <= 2.0 m, split into individual lanes
    #    (`granularity="lane"`), with 3.2 m track corridor `difference` carving!
    # ------------------------------------------------------------------
    raw_roads = []
    osm_enriched_cnt, osm_newer_cnt, bus_lane_cnt = 0, 0, 0

    for rf in bdot_roads:
        p = rf["props"]
        klasa = p.get("klasaDrogi", "droga wewnętrzna")
        ccode = _road_class_code(klasa)
        for line in iter_lines(rf["geom"], 1.0):
            road_lines_for_az.append((line, "OT_SKJZ_L"))
            enr = _enrich_road_from_osm(line, p, osm)
            if enr["osm_applied"]:
                osm_enriched_cnt += 1
            if enr["osm_newer"]:
                osm_newer_cnt += 1
            if enr["bus_lanes"]:
                bus_lane_cnt += 1
            lanes_int = int(enr["lanes"]) if str(enr["lanes"]).isdigit() else None
            w = enr["width_bdot"] if enr["width_bdot"] else _fallback_width(klasa, lanes_int)
            w = max(3.0, min(16.0, w))
            raw_roads.append({
                "line": line, "half_w": w / 2.0, "width_m": round(w, 1),
                "street": enr["street"], "klasa": klasa, "ccode": ccode,
                "material": enr["material"], "lanes": enr["lanes"],
                "lanes_fwd": enr["lanes_fwd"], "lanes_bwd": enr["lanes_bwd"],
                "bus_lanes": enr["bus_lanes"], "turn_lanes": enr["turn_lanes"],
                "cycleway_tag": enr["cycleway_tag"], "oneway": enr["oneway"],
                "maxspeed": enr["maxspeed"], "bdot_version": enr["bdot_version"],
                "osm_way_id": enr["osm_way_id"], "osm_timestamp": enr["osm_timestamp"],
                "osm_newer": enr["osm_newer"], "osm_applied": enr["osm_applied"],
                "osm_dir_unit": enr.get("osm_dir_unit"),
            })

    trimmed_roads, intersections = _trim_road_network(raw_roads)

    # ------------------------------------------------------------------
    # 4A. Road & Track Longitudinal Profile Smoothing (1D Gaussian sigma = 12.0 m)
    #     + Shared Averaged Grade on every merged tran:Intersection cluster!
    #     Eliminates local construction-era NMT artifacts (e.g. Sikorskiego/Sobieskiego/Wilanowska)
    #     while keeping untouched high-res NMT on Skarpa Warszawska, parks & open terrain.
    # ------------------------------------------------------------------
    PROFILE_SIGMA_M = 12.0
    # Pre-smooth every continuous trimmed road centerline & active OSM track
    road_prelim = []
    for seg in trimmed_roads:
        bpts, bnorms, bsm_z = _smooth_line_nmt(seg["trimmed_line"], dem, sigma_m=PROFILE_SIGMA_M, densify_step=2.0)
        road_prelim.append((bpts, bnorms, bsm_z))

    track_prelim = []
    for trk in raw_active_tracks:
        tpts, tnorms, tsm_z = _smooth_line_nmt(trk["line"], dem, sigma_m=PROFILE_SIGMA_M, densify_step=2.0)
        track_prelim.append((tpts, tnorms, tsm_z))

    # Merge overlapping tran:Intersection polygons via unary_union + buffer(0.2).buffer(-0.2)
    merged_inter_entries = []
    raw_inter_valid = [isec for isec in intersections if isec["poly"] is not None and not isec["poly"].is_empty]
    if raw_inter_valid:
        raw_jpolys = [isec["poly"] for isec in raw_inter_valid]
        raw_jtree = STRtree(raw_jpolys)
        merged_inter_geom = unary_union(raw_jpolys).buffer(0.2, join_style=2).buffer(-0.2, join_style=2)
        for m_idx, mpoly in enumerate(iter_polygons(merged_inter_geom, 2.0), start=1):
            hit_idxs = raw_jtree.query(mpoly)
            constituents = [raw_inter_valid[int(hi)] for hi in hit_idxs if raw_jpolys[int(hi)].intersects(mpoly)]
            if not constituents:
                streets = ["Skrzyżowanie"]
                deg_sum = 3
                cand_pts = [mpoly.centroid]
            else:
                streets = sorted({st for c in constituents for st in c["streets"]})
                deg_sum = sum(c["degree"] for c in constituents)
                cand_pts = [Point(c["center"][0], c["center"][1]) for c in constituents] + [mpoly.centroid]
            merged_inter_entries.append({
                "m_idx": m_idx, "mpoly": mpoly, "mpoly_buf": mpoly.buffer(2.5),
                "streets": streets, "deg_sum": deg_sum, "cand_pts": cand_pts,
                "samples": [], "z_fn": None,
            })

    merged_inter_tree = STRtree([e["mpoly_buf"] for e in merged_inter_entries]) if merged_inter_entries else None

    # Accumulate smoothed endpoint Z of every incoming road branch onto its merged intersection cluster
    road_endpoint_inters = []  # per trimmed_road: (start_inter_idx or None, end_inter_idx or None)
    for r_i, (bpts, _, bsm_z) in enumerate(road_prelim):
        s_inter, e_inter = None, None
        if merged_inter_tree is not None and len(bpts) >= 2:
            p0, p1 = Point(bpts[0][0], bpts[0][1]), Point(bpts[-1][0], bpts[-1][1])
            for mi in merged_inter_tree.query(p0):
                mi = int(mi)
                if merged_inter_entries[mi]["mpoly_buf"].contains(p0):
                    s_inter = mi
                    merged_inter_entries[mi]["samples"].append((bpts[0][0], bpts[0][1], float(bsm_z[0])))
                    break
            for mi in merged_inter_tree.query(p1):
                mi = int(mi)
                if merged_inter_entries[mi]["mpoly_buf"].contains(p1):
                    e_inter = mi
                    merged_inter_entries[mi]["samples"].append((bpts[-1][0], bpts[-1][1], float(bsm_z[-1])))
                    break
        road_endpoint_inters.append((s_inter, e_inter))

    # Also include crossing active OSM tracks in junction average grade
    if merged_inter_tree is not None:
        for tpts, _, tsm_z in track_prelim:
            if len(tpts) < 2:
                continue
            tln = LineString(tpts)
            for mi in merged_inter_tree.query(tln):
                mi = int(mi)
                mb = merged_inter_entries[mi]["mpoly_buf"]
                if not mb.intersects(tln):
                    continue
                for k_pt in range(0, len(tpts), 3):
                    px, py = tpts[k_pt]
                    if mb.contains(Point(px, py)):
                        merged_inter_entries[mi]["samples"].append((px, py, float(tsm_z[k_pt])))

    # Fit smooth shared averaged elevation function z_fn(e, n) for every merged tran:Intersection!
    for entry in merged_inter_entries:
        if not entry["samples"]:
            c_pt = entry["mpoly"].centroid
            entry["samples"].append((c_pt.x, c_pt.y, dem.sample_nmt(c_pt.x, c_pt.y)))
        entry["z_fn"] = fit_junction_plane(entry["samples"], max_slope=0.06)

    # ------------------------------------------------------------------
    # 4B. Emit Roads, Lanes, Bus Lanes & Lane Markings using PINNED Smoothed Profiles!
    # ------------------------------------------------------------------
    road_chunks, road_ids, road_cc, lane_mark_chunks = [], [], [], []
    bus_chunks, bus_ids, bus_meta = [], [], []
    road_meta = []
    road_gml_sections = collections.defaultdict(list)
    total_lane_spaces = 0
    carved_road_lanes = 0
    carved_intersections = 0
    overture_matched_roads = 0
    overture_lrs_splits = 0
    overture_matched_conns = 0
    overture_prohib_nodes = 0
    overture_enriched_paths = 0
    bus_dir_reversed_cnt = 0
    turn_lane_cnt = 0

    for seg_i_raw, seg in enumerate(trimmed_roads):
        base_line = seg["trimmed_line"]
        base_L = base_line.length
        bpts_pre, _, _ = road_prelim[seg_i_raw]
        if len(bpts_pre) < 2:
            continue
        s_inter, e_inter = road_endpoint_inters[seg_i_raw]
        z_pin_s = merged_inter_entries[s_inter]["z_fn"](bpts_pre[0][0], bpts_pre[0][1]) if s_inter is not None else None
        z_pin_e = merged_inter_entries[e_inter]["z_fn"](bpts_pre[-1][0], bpts_pre[-1][1]) if e_inter is not None else None
        base_pts, _, base_z_sm = _smooth_line_nmt(
            base_line, dem, sigma_m=PROFILE_SIGMA_M, densify_step=2.0,
            z_start_pin=z_pin_s, z_end_pin=z_pin_e,
        )

        # Match Overture Maps (`subtype='road'`, directional buffer + azimuth <= 15 deg)
        # and split longitudinally at LRS `between: [start, end]` transitions!
        ov_slices = overture.match_road_lrs(base_line, seg["street"]) if overture is not None else None
        if ov_slices:
            overture_matched_roads += 1
            if len(ov_slices) > 1:
                overture_lrs_splits += len(ov_slices) - 1
            sub_specs = []
            for sl in ov_slices:
                sub_ln = base_line if (sl["t0"] <= 1e-4 and sl["t1"] >= 1.0 - 1e-4) else substring(base_line, sl["t0"] * base_L, sl["t1"] * base_L)
                if sub_ln.length < 0.6:
                    continue
                sub_specs.append((sub_ln, sl))
            if not sub_specs:
                sub_specs = [(base_line, ov_slices[0])]
        else:
            sub_specs = [(base_line, None)]

        for sub_line, ov_sl in sub_specs:
            # Merge Overture LRS attributes (filling missing speed, surface, width/lanes, access, usage)
            seg_eff = dict(seg)
            ov_id = ov_sl["overture_id"] if ov_sl else ""
            ov_lrs = f"[{ov_sl['ov_b0']:.3f}, {ov_sl['ov_b1']:.3f}]" if ov_sl else ""
            ov_spd = ov_sl["ov_speed"] if ov_sl else ""
            ov_surf = ov_sl["ov_surface"] if ov_sl else ""
            ov_acc = ov_sl["ov_access"] if ov_sl else ""
            ov_cls = ov_sl["ov_class"] if ov_sl else ""
            ov_usage = ov_sl["ov_usage"] if ov_sl else "car"

            if ov_sl:
                if ov_spd and not seg_eff["maxspeed"]:
                    seg_eff["maxspeed"] = ov_spd
                if ov_surf and not seg_eff["material"]:
                    seg_eff["material"] = ov_surf
                if ov_sl["ov_oneway"] and not seg_eff["oneway"]:
                    seg_eff["oneway"] = "yes"
                if ov_sl["ov_lanes"]:
                    seg_eff["lanes"] = str(ov_sl["ov_lanes"])
                elif ov_sl["ov_width"] and ov_sl["ov_width"] >= 3.0:
                    seg_eff["width_m"] = round(max(3.0, min(16.0, ov_sl["ov_width"])), 1)
                    seg_eff["half_w"] = seg_eff["width_m"] / 2.0
                if ov_usage == "bus" and not seg_eff["bus_lanes"]:
                    seg_eff["bus_lanes"] = "overture:bus"

            # Verify travel-direction alignment between BDOT10k axis and Overture/OSM traffic vector:
            # If dot(u_bdot, u_traffic) < 0 -> reverse vertex order so outer right bus lane (-hw side)
            # ALWAYS sits on the RIGHT side in the direction of travel!
            u_bdot = line_dir_unit(sub_line)
            ref_dir = (ov_sl.get("ov_dir_unit") if ov_sl else None) or seg_eff.get("osm_dir_unit")
            if ref_dir is not None:
                if (u_bdot[0] * ref_dir[0] + u_bdot[1] * ref_dir[1]) < 0.0:
                    sub_line = shapely.reverse(sub_line)
                    if seg_eff.get("bus_lanes"):
                        bus_dir_reversed_cnt += 1

            # Densify sub-section to <= 2.0 m and sample pinned smooth longitudinal profile Z!
            pts, normals = compute_polyline_normals(sub_line, densify_step=2.0)
            if len(pts) < 2:
                continue
            z_sub = np.array([sample_polyline_profile_z(base_pts, base_z_sm, p[0], p[1]) for p in pts], dtype=np.float64)

            lane_plan = _parse_lane_plan(seg_eff)
            if ov_sl and ov_sl.get("ov_width") and ov_sl["ov_width"] > seg["width_m"] + 1.8 and len(lane_plan) < 6:
                lane_plan.append({
                    "index": len(lane_plan), "func": "turnLane", "is_bus": False,
                    "is_turn": True, "direction": "forwards", "turn": "right",
                })
            turn_lane_cnt += sum(1 for l in lane_plan if l.get("is_turn"))
            n_lanes = len(lane_plan)
            W = seg_eff["width_m"]
            hw = W / 2.0

            has_bus = any(l["is_bus"] for l in lane_plan)
            if has_bus:
                bus_count_in_seg = sum(1 for l in lane_plan if l["is_bus"])
                if n_lanes == 1:
                    lane_widths = [min(3.25, W)]
                else:
                    bus_w = min(3.25, max(2.6, W * 0.55 / bus_count_in_seg))
                    rem_w = max(1.8 * (n_lanes - bus_count_in_seg), W - bus_w * bus_count_in_seg)
                    drv_w = rem_w / max(1, (n_lanes - bus_count_in_seg))
                    lane_widths = [bus_w if l["is_bus"] else drv_w for l in lane_plan]
                tot_w = sum(lane_widths)
                hw_eff = tot_w / 2.0
            else:
                lane_widths = [W / n_lanes] * n_lanes
                hw_eff = hw

            local_track_cut = None
            if track_carve_tree is not None:
                seg_env = sub_line.buffer(hw_eff + 0.5, cap_style=2)
                thits = track_carve_tree.query(seg_env)
                if len(thits) > 0:
                    cands = [track_carve_polys[int(ci)] for ci in thits if track_carve_polys[int(ci)].intersects(seg_env)]
                    if cands:
                        local_track_cut = unary_union(cands)

            seg_idx = len(road_meta)
            gml_lanes = []
            cur_off = hw_eff

            for li, ln in enumerate(lane_plan):
                lw_i = lane_widths[li]
                off_l = cur_off
                off_r = cur_off - lw_i
                cur_off = off_r

                L_pts, R_pts = offset_strip(pts, normals, off_l, off_r)
                is_bus_lane = ln["is_bus"]
                z_lane = Z_OFF_BUS_LANE if is_bus_lane else Z_OFF_SKJZ_ROAD
                cc_val = 5 if is_bus_lane else seg_eff["ccode"]
                lane_usage = "bus" if is_bus_lane else ov_usage

                bus_idx_for_lane = len(bus_meta) if is_bus_lane else -1
                lane_emitted = False

                def _emit_strip_untrimmed():
                    arr = _pack_ribbon_tris_profile(L_pts, R_pts, z_sub, z_lane, center_e, center_n)
                    if arr is None:
                        return False
                    ntris = len(arr) // 3
                    if is_bus_lane:
                        bus_chunks.append(arr)
                        bus_ids.append(np.full(ntris, bus_idx_for_lane, dtype=np.uint32))
                    else:
                        road_chunks.append(arr)
                        road_ids.append(np.full(ntris, seg_idx, dtype=np.uint32))
                        road_cc.append(np.full(ntris, cc_val, dtype=np.uint8))
                    ring3 = [(L_pts[i][0], L_pts[i][1], round(float(z_sub[i]) + z_lane, 2)) for i in range(len(L_pts))] + [
                        (R_pts[i][0], R_pts[i][1], round(float(z_sub[i]) + z_lane, 2)) for i in range(len(R_pts) - 1, -1, -1)
                    ]
                    gml_lanes.append({
                        "index": str(li), "func": ln["func"], "usage": lane_usage,
                        "z_off": z_lane, "direction": ln["direction"], "turn": ln["turn"],
                        "ring3": ring3,
                    })
                    return True

                if local_track_cut is not None:
                    lane_poly = Polygon(L_pts + list(reversed(R_pts)))
                    if not lane_poly.is_valid:
                        lane_poly = lane_poly.buffer(0)
                    if lane_poly.is_empty:
                        continue
                    if lane_poly.intersects(local_track_cut):
                        carved = lane_poly.difference(local_track_cut)
                        carved_road_lanes += 1
                        sub_idx = 0
                        for sub_poly in iter_polygons(carved, 0.4):
                            tris_2d = triangulate_polygon_to_tris_2d(sub_poly, densify_step=2.0)
                            if not tris_2d:
                                continue
                            arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
                            for ti, (pa, pb, pc) in enumerate(tris_2d):
                                k = ti * 3
                                arr[k] = (pa[0] - center_e, sample_polyline_profile_z(pts, z_sub, pa[0], pa[1]) + z_lane - Z_REF, -(pa[1] - center_n))
                                arr[k + 1] = (pc[0] - center_e, sample_polyline_profile_z(pts, z_sub, pc[0], pc[1]) + z_lane - Z_REF, -(pc[1] - center_n))
                                arr[k + 2] = (pb[0] - center_e, sample_polyline_profile_z(pts, z_sub, pb[0], pb[1]) + z_lane - Z_REF, -(pb[1] - center_n))
                            if is_bus_lane:
                                bus_chunks.append(arr)
                                bus_ids.append(np.full(len(tris_2d), bus_idx_for_lane, dtype=np.uint32))
                            else:
                                road_chunks.append(arr)
                                road_ids.append(np.full(len(tris_2d), seg_idx, dtype=np.uint32))
                                road_cc.append(np.full(len(tris_2d), cc_val, dtype=np.uint8))
                            ext_c = orient_ccw_ring(sub_poly.exterior.coords)
                            ring3 = [(e, n, round(sample_polyline_profile_z(pts, z_sub, e, n) + z_lane, 2)) for e, n in ext_c]
                            holes3 = [
                                [(e, n, round(sample_polyline_profile_z(pts, z_sub, e, n) + z_lane, 2)) for e, n in reversed(orient_ccw_ring(h.coords))]
                                for h in sub_poly.interiors if len(orient_ccw_ring(h.coords)) >= 3
                            ]
                            gml_lanes.append({
                                "index": f"{li}_{sub_idx}", "func": ln["func"], "usage": lane_usage,
                                "z_off": z_lane, "direction": ln["direction"], "turn": ln["turn"],
                                "poly": sub_poly, "ring3": ring3, "holes3": holes3,
                            })
                            total_lane_spaces += 1
                            lane_emitted = True
                            sub_idx += 1
                    else:
                        if _emit_strip_untrimmed():
                            total_lane_spaces += 1
                            lane_emitted = True
                else:
                    if _emit_strip_untrimmed():
                        total_lane_spaces += 1
                        lane_emitted = True

                if is_bus_lane and lane_emitted:
                    bus_meta.append({
                        "id": f"TRAN_BUS_{bus_idx_for_lane+1:04d}",
                        "name": f"BUSPAS — {seg_eff['street']}",
                        "street": seg_eff["street"],
                        "w": round(lw_i, 2),
                        "bus_tag": seg_eff["bus_lanes"] or "busLane",
                        "spd": seg_eff["maxspeed"] or ov_spd,
                        "mat": ov_surf or seg_eff["material"],
                        "ov_id": ov_id,
                        "ov_lrs": ov_lrs,
                        "dir": ln["direction"],
                    })

                # Lane divider line between adjacent lanes using smoothed z_sub!
                if li > 0 and n_lanes >= 2:
                    div_pts = [(p[0] + n[0] * off_l, p[1] + n[1] * off_l) for p, n in zip(pts, normals)]
                    if local_track_cut is not None:
                        div_geom = LineString(div_pts).difference(local_track_cut)
                        for dln in iter_lines(div_geom, 0.5):
                            dc = list(dln.coords)
                            d_segs = np.empty(((len(dc) - 1) * 2, 3), dtype=np.float32)
                            for i in range(len(dc) - 1):
                                a, b = dc[i], dc[i + 1]
                                d_segs[i * 2] = (a[0] - center_e, sample_polyline_profile_z(pts, z_sub, a[0], a[1]) + Z_OFF_LANE_MARK - Z_REF, -(a[1] - center_n))
                                d_segs[i * 2 + 1] = (b[0] - center_e, sample_polyline_profile_z(pts, z_sub, b[0], b[1]) + Z_OFF_LANE_MARK - Z_REF, -(b[1] - center_n))
                            lane_mark_chunks.append(d_segs)
                    else:
                        d_segs = np.empty(((len(div_pts) - 1) * 2, 3), dtype=np.float32)
                        for i in range(len(div_pts) - 1):
                            a, b = div_pts[i], div_pts[i + 1]
                            d_segs[i * 2] = (a[0] - center_e, float(z_sub[i]) + Z_OFF_LANE_MARK - Z_REF, -(a[1] - center_n))
                            d_segs[i * 2 + 1] = (b[0] - center_e, float(z_sub[i + 1]) + Z_OFF_LANE_MARK - Z_REF, -(b[1] - center_n))
                        lane_mark_chunks.append(d_segs)

            if not gml_lanes:
                continue

            road_meta.append({
                "id": f"TRAN_RD_{seg_idx+1:05d}",
                "name": seg_eff["street"], "klasa": seg_eff["klasa"],
                "cc": 5 if has_bus else seg_eff["ccode"],
                "w": seg_eff["width_m"], "mat": seg_eff["material"],
                "lanes": str(n_lanes), "bus": seg_eff["bus_lanes"], "turn": seg_eff["turn_lanes"],
                "oneway": seg_eff["oneway"], "spd": seg_eff["maxspeed"], "bver": seg_eff["bdot_version"][:10],
                "oid": seg_eff["osm_way_id"], "ots": seg_eff["osm_timestamp"][:10],
                "onew": 1 if seg_eff["osm_newer"] else 0, "oapp": seg_eff["osm_applied"],
                "tr": f"{seg_eff['trim_s']}/{seg_eff['trim_e']}",
                "ov_id": ov_id, "ov_lrs": ov_lrs, "ov_spd": ov_spd,
                "ov_surf": ov_surf, "ov_acc": ov_acc, "ov_cls": ov_cls, "ov_usage": ov_usage,
            })
            road_gml_sections[seg_eff["street"]].append({
                "klasa": seg_eff["klasa"], "material": ov_surf or seg_eff["material"],
                "lanes_meta": seg_eff["lanes"] or str(n_lanes), "bus_lanes": seg_eff["bus_lanes"],
                "maxspeed": seg_eff["maxspeed"] or ov_spd, "osm_timestamp": seg_eff["osm_timestamp"],
                "overture_id": ov_id, "ov_lrs": ov_lrs, "ov_spd": ov_spd,
                "ov_surf": ov_surf, "ov_acc": ov_acc, "ov_cls": ov_cls, "ov_usage": ov_usage,
                "lanes": gml_lanes,
            })

    # ------------------------------------------------------------------
    # 4C. Emit Merged tran:Intersection Aprons on Shared Smoothed Grade (Z + 0.058 m)!
    # ------------------------------------------------------------------
    inter_chunks, inter_ids, inter_meta, intersections_gml = [], [], [], []
    for entry in merged_inter_entries:
        mpoly = entry["mpoly"]
        z_fn = entry["z_fn"]
        ipoly = mpoly
        d_step = 4.0
        if track_carve_tree is not None:
            ihits = track_carve_tree.query(ipoly)
            if len(ihits) > 0:
                cands = [track_carve_polys[int(ci)] for ci in ihits if track_carve_polys[int(ci)].intersects(ipoly)]
                if cands:
                    ipoly = ipoly.difference(unary_union(cands))
                    carved_intersections += 1
                    d_step = 2.0
        sub_polys = list(iter_polygons(ipoly, 0.5))
        if not sub_polys:
            continue

        ov_conn = None
        if overture is not None:
            for pt_c in entry["cand_pts"]:
                mc = overture.match_connector(pt_c, radius=5.0)
                if mc is not None:
                    if ov_conn is None or mc["prohibited_count"] > ov_conn["prohibited_count"] or (
                        mc["prohibited_count"] == ov_conn["prohibited_count"] and mc["dist_m"] < ov_conn["dist_m"]
                    ):
                        ov_conn = mc
        if ov_conn:
            overture_matched_conns += 1
            if ov_conn["prohibited_count"] > 0:
                overture_prohib_nodes += 1

        i_idx = len(inter_meta)
        got_tris = False
        for sp in sub_polys:
            tris_2d = triangulate_polygon_to_tris_2d(sp, densify_step=d_step)
            if not tris_2d:
                continue
            got_tris = True
            arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
            for ti, (pa, pb, pc) in enumerate(tris_2d):
                k = ti * 3
                arr[k] = (pa[0] - center_e, z_fn(pa[0], pa[1]) + Z_OFF_INTERSECTION - Z_REF, -(pa[1] - center_n))
                arr[k + 1] = (pc[0] - center_e, z_fn(pc[0], pc[1]) + Z_OFF_INTERSECTION - Z_REF, -(pc[1] - center_n))
                arr[k + 2] = (pb[0] - center_e, z_fn(pb[0], pb[1]) + Z_OFF_INTERSECTION - Z_REF, -(pb[1] - center_n))
            inter_chunks.append(arr)
            inter_ids.append(np.full(len(tris_2d), i_idx, dtype=np.uint32))
        if got_tris:
            cent = mpoly.centroid
            gid = f"TRAN_INTER_{entry['m_idx']:04d}"
            nm = "Węzeł: " + " / ".join(entry["streets"][:3])
            inter_meta.append({
                "id": gid, "name": nm, "deg": entry["deg_sum"],
                "ce": round(cent.x, 1), "cn": round(cent.y, 1),
                "ov_id": ov_conn["overture_id"] if ov_conn else "",
                "ov_dist": ov_conn["dist_m"] if ov_conn else -1,
                "ov_prohib": ov_conn["prohibited_count"] if ov_conn else 0,
                "ov_rel": ov_conn["permitted_relations"] if ov_conn else "",
            })
            intersections_gml.append({
                "gml_id": gid, "name": nm, "polys": sub_polys,
                "ov_conn": ov_conn, "z_fn": z_fn,
            })

    # ------------------------------------------------------------------
    # 4D. Emit Active OSM Tracks Split into <= 25 m Segments Using Continuous Smoothed Profile
    #     (1D Gaussian sigma=12m + shared tran:Intersection grades across every junction!)
    # ------------------------------------------------------------------
    tram_chunks, tram_ids, rail_tri_chunks, sleeper_line_chunks = [], [], [], []
    track_records = []

    def emit_track_chunk(sub_line, full_pts, full_z_sm, rw_type, name, src_label, osm_id, bdot_ver):
        pts, normals = compute_polyline_normals(sub_line, densify_step=2.0)
        if len(pts) < 2:
            return
        z_tr = np.array([sample_polyline_profile_z(full_pts, full_z_sm, p[0], p[1]) for p in pts], dtype=np.float64)

        L_bed, R_bed = offset_strip(pts, normals, 1.15, -1.15)
        arr = _pack_ribbon_tris_profile(L_bed, R_bed, z_tr, Z_OFF_SKTR_TRACK, center_e, center_n)
        if arr is None:
            return
        t_idx = len(track_records)
        tram_chunks.append(arr)
        tram_ids.append(np.full(len(arr) // 3, t_idx, dtype=np.uint32))

        for r_off in (0.7175, -0.7175):
            Lr, Rr = offset_strip(pts, normals, r_off + 0.06, r_off - 0.06)
            r_arr = _pack_ribbon_tris_profile(Lr, Rr, z_tr, Z_OFF_RAILS, center_e, center_n)
            if r_arr is not None:
                rail_tri_chunks.append(r_arr)

        n_sl = max(1, int(sub_line.length / 2.0))
        sl_segs = np.empty((n_sl * 2, 3), dtype=np.float32)
        sl_valid = 0
        for s_i in range(n_sl):
            dist = (s_i + 0.5) * (sub_line.length / n_sl)
            p_c = sub_line.interpolate(dist)
            p_n = sub_line.interpolate(min(sub_line.length, dist + 0.5))
            dx, dy = p_n.x - p_c.x, p_n.y - p_c.y
            ln_d = math.hypot(dx, dy)
            if ln_d < 1e-6:
                continue
            nx, ny = -dy / ln_d, dx / ln_d
            z_s = sample_polyline_profile_z(pts, z_tr, p_c.x, p_c.y) + Z_OFF_SLEEPERS - Z_REF
            sl_segs[sl_valid * 2] = (p_c.x + nx * 1.05 - center_e, z_s, -(p_c.y + ny * 1.05 - center_n))
            sl_segs[sl_valid * 2 + 1] = (p_c.x - nx * 1.05 - center_e, z_s, -(p_c.y - ny * 1.05 - center_n))
            sl_valid += 1
        if sl_valid > 0:
            sleeper_line_chunks.append(sl_segs[:sl_valid * 2])

        ring3 = [(L_bed[i][0], L_bed[i][1], round(float(z_tr[i]) + Z_OFF_SKTR_TRACK, 2)) for i in range(len(L_bed))] + [
            (R_bed[i][0], R_bed[i][1], round(float(z_tr[i]) + Z_OFF_SKTR_TRACK, 2)) for i in range(len(R_bed) - 1, -1, -1)
        ]
        track_records.append({
            "id": f"TRAN_TRACK_{t_idx+1:04d}",
            "name": name, "rw_type": rw_type, "src": src_label,
            "osm_id": osm_id, "ver": bdot_ver,
            "L": L_bed, "R": R_bed, "ring3": ring3,
        })

    for t_i, trk in enumerate(raw_active_tracks):
        full_pts, _, full_z_sm = track_prelim[t_i]
        if len(full_pts) < 2:
            continue
        # Blend track vertices passing through merged tran:Intersection aprons onto shared junction grade
        if merged_inter_tree is not None:
            tln = LineString(full_pts)
            ihits = merged_inter_tree.query(tln)
            if len(ihits) > 0:
                matched_inters = [merged_inter_entries[int(mi)] for mi in ihits if merged_inter_entries[int(mi)]["mpoly_buf"].intersects(tln)]
                if matched_inters:
                    z_adj = full_z_sm.copy()
                    changed = False
                    for pi, (px, py) in enumerate(full_pts):
                        pt_p = Point(px, py)
                        for me in matched_inters:
                            if me["mpoly_buf"].contains(pt_p):
                                z_adj[pi] = me["z_fn"](px, py)
                                changed = True
                                break
                    if changed:
                        # Light 6m Gaussian blend eliminates any step at junction entry/exit
                        full_z_sm = smooth_profile_gaussian_1d(full_pts, z_adj, sigma_m=6.0)

        ln = trk["line"]
        if ln.length > 25.0:
            n_chunks = int(math.ceil(ln.length / 25.0))
            step = ln.length / n_chunks
            for ci_s in range(n_chunks):
                sub_tr = substring(ln, ci_s * step, min(ln.length, (ci_s + 1) * step))
                if sub_tr.length >= 1.0:
                    emit_track_chunk(sub_tr, full_pts, full_z_sm, trk["rw_type"], trk["name"], trk["src"], trk["osm_id"], trk["ver"])
        else:
            emit_track_chunk(ln, full_pts, full_z_sm, trk["rw_type"], trk["name"], trk["src"], trk["osm_id"], trk["ver"])

    # ------------------------------------------------------------------
    # 5. Footpaths & Dedicated Cycleways — 100% Active OSM ONLY (no BDOT10k OT_SKRP_L duplicates!)
    #    - Active OSM `highway=cycleway`, `highway=footway`, `highway=path` (bicycle=yes/designated -> cycle)
    #    - Excludes proposed/construction/disused, `footway=crossing`, and connectors inside tran:Intersection aprons!
    # ------------------------------------------------------------------
    foot_chunks, cycle_chunks = [], []
    foot_count, cycle_count = 0, 0
    inter_apron_union = unary_union([e["mpoly"] for e in merged_inter_entries]) if merged_inter_entries else None
    inter_apron_tree = STRtree([e["mpoly"] for e in merged_inter_entries]) if merged_inter_entries else None

    def _clip_out_intersections(geom):
        if inter_apron_tree is None:
            return geom
        hits = inter_apron_tree.query(geom)
        if len(hits) == 0:
            return geom
        cands = [merged_inter_entries[int(hi)]["mpoly"] for hi in hits if merged_inter_entries[int(hi)]["mpoly"].intersects(geom)]
        if not cands:
            return geom
        return geom.difference(unary_union(cands))

    for fw in osm.footways:
        g = fw["geom"]
        if not bdot.prep_mokotow.intersects(g):
            continue
        cl = g if bdot.prep_mokotow.contains(g) else g.intersection(bdot.mokotow_poly)
        cl = _clip_out_intersections(cl)
        for line in iter_lines(cl, 2.5):
            if overture is not None and overture.match_path_lrs(line, max_dist=8.0):
                overture_enriched_paths += 1
            L_pts, R_pts, _ = polyline_to_ribbon_strips(line, 0.85, densify_step=14.0)
            arr = _pack_ribbon_tris(L_pts, R_pts, dem, Z_OFF_SKDR_CYCLE, center_e, center_n)
            if arr is not None:
                foot_chunks.append(arr)
                foot_count += 1

    for cw in osm.cycleways:
        g = cw["geom"]
        if not bdot.prep_mokotow.intersects(g):
            continue
        cl = g if bdot.prep_mokotow.contains(g) else g.intersection(bdot.mokotow_poly)
        cl = _clip_out_intersections(cl)
        for line in iter_lines(cl, 2.0):
            if overture is not None and overture.match_path_lrs(line, max_dist=8.0):
                overture_enriched_paths += 1
            L_pts, R_pts, _ = polyline_to_ribbon_strips(line, 1.25, densify_step=12.0)
            arr = _pack_ribbon_tris(L_pts, R_pts, dem, Z_OFF_SKDR_CYCLE + 0.003, center_e, center_n)
            if arr is not None:
                cycle_chunks.append(arr)
                cycle_count += 1

    # Build SEPARATE STRtrees for active OSM tram tracks & BDOT10k roads (front-facing ZTM stop alignment!)
    corridor_geoms = [g for g, _ in road_lines_for_az]
    corridor_types = [t for _, t in road_lines_for_az]
    corridor_tree = STRtree(corridor_geoms) if corridor_geoms else None
    tram_corridor_geoms = list(active_osm_track_lines)
    tram_corridor_tree = STRtree(tram_corridor_geoms) if tram_corridor_geoms else None
    road_corridor_geoms = [g for g, t in road_lines_for_az if t == "OT_SKJZ_L"]
    road_corridor_tree = STRtree(road_corridor_geoms) if road_corridor_geoms else None

    return {
        "ptkm_pos": np.concatenate(ptkm_chunks, axis=0) if ptkm_chunks else np.zeros((0, 3), dtype=np.float32),
        "ptkm_records": ptkm_records,
        "median_pos": np.concatenate(median_chunks, axis=0) if median_chunks else np.zeros((0, 3), dtype=np.float32),
        "median_records": median_records,
        "road_pos": np.concatenate(road_chunks, axis=0) if road_chunks else np.zeros((0, 3), dtype=np.float32),
        "road_ids": np.concatenate(road_ids, axis=0) if road_ids else np.zeros((0,), dtype=np.uint32),
        "road_cc": np.concatenate(road_cc, axis=0) if road_cc else np.zeros((0,), dtype=np.uint8),
        "bus_pos": np.concatenate(bus_chunks, axis=0) if bus_chunks else np.zeros((0, 3), dtype=np.float32),
        "bus_ids": np.concatenate(bus_ids, axis=0) if bus_ids else np.zeros((0,), dtype=np.uint32),
        "bus_meta": bus_meta,
        "lane_mark_pos": np.concatenate(lane_mark_chunks, axis=0) if lane_mark_chunks else np.zeros((0, 3), dtype=np.float32),
        "road_meta": road_meta,
        "road_gml_sections": road_gml_sections,
        "inter_pos": np.concatenate(inter_chunks, axis=0) if inter_chunks else np.zeros((0, 3), dtype=np.float32),
        "inter_ids": np.concatenate(inter_ids, axis=0) if inter_ids else np.zeros((0,), dtype=np.uint32),
        "inter_meta": inter_meta,
        "intersections_gml": intersections_gml,
        "foot_pos": np.concatenate(foot_chunks, axis=0) if foot_chunks else np.zeros((0, 3), dtype=np.float32),
        "cycle_pos": np.concatenate(cycle_chunks, axis=0) if cycle_chunks else np.zeros((0, 3), dtype=np.float32),
        "tram_pos": np.concatenate(tram_chunks, axis=0) if tram_chunks else np.zeros((0, 3), dtype=np.float32),
        "tram_ids": np.concatenate(tram_ids, axis=0) if tram_ids else np.zeros((0,), dtype=np.uint32),
        "rail_pos": np.concatenate(rail_tri_chunks, axis=0) if rail_tri_chunks else np.zeros((0, 3), dtype=np.float32),
        "sleeper_pos": np.concatenate(sleeper_line_chunks, axis=0) if sleeper_line_chunks else np.zeros((0, 3), dtype=np.float32),
        "track_records": track_records,
        "corridor_tree": corridor_tree,
        "corridor_geoms": corridor_geoms,
        "corridor_types": corridor_types,
        "tram_corridor_tree": tram_corridor_tree,
        "tram_corridor_geoms": tram_corridor_geoms,
        "road_corridor_tree": road_corridor_tree,
        "road_corridor_geoms": road_corridor_geoms,
        "smoothed_track_profiles": [(pts, z_sm) for pts, _, z_sm in track_prelim if len(pts) >= 2],
        "stats": {
            "streets": len(road_gml_sections),
            "road_segments": len(road_meta),
            "lane_traffic_spaces": total_lane_spaces,
            "turn_lanes": turn_lane_cnt,
            "intersections": len(inter_meta),
            "individual_tracks": len(track_records),
            "independent_osm_tracks": independent_osm_track_cnt,
            "carved_road_lanes": carved_road_lanes,
            "carved_intersections": carved_intersections,
            "footpaths": foot_count,
            "cycleways": cycle_count,
            "ptkm_plazas": len(ptkm_records),
            "green_medians": len(median_records),
            "osm_enriched_roads": osm_enriched_cnt,
            "osm_newer_roads": osm_newer_cnt,
            "bus_lane_segments": len(bus_meta),
            "bus_dir_reversed": bus_dir_reversed_cnt,
            "overture_release": overture.release if overture is not None else "",
            "overture_matched_roads": overture_matched_roads,
            "overture_lrs_splits": overture_lrs_splits,
            "overture_enriched_paths": overture_enriched_paths,
            "overture_matched_connectors": overture_matched_conns,
            "overture_prohibited_turn_nodes": overture_prohib_nodes,
        },
    }
