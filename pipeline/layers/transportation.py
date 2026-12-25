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
from shapely.ops import substring, unary_union
from shapely.strtree import STRtree

from pipeline.config import (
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
    iter_lines,
    iter_polygons,
    line_dir_unit,
    offset_strip,
    parse_iso_dt,
    polyline_to_ribbon_strips,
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
        if oneway:
            direction = "forwards"
        elif n_lanes == 1:
            direction = "both"
        else:
            direction = "forwards" if li < n_fwd else "backwards"

        lanes.append({
            "index": li,
            "func": "busLane" if is_bus else "drivingLane",
            "is_bus": is_bus,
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


def build_transportation_layer(bdot, dem, osm, center_e, center_n):
    bdot_roads = bdot.load_layer("OT_SKJZ_L")
    bdot_trams = bdot.load_layer("OT_SKTR_L")
    bdot_paths = bdot.load_layer("OT_SKRP_L")
    bdot_ptkm = bdot.load_layer("OT_PTKM_A")
    bdot_ptpl = bdot.load_layer("OT_PTPL_A")
    bdot_pttr = bdot.load_layer("OT_PTTR_A")

    # ------------------------------------------------------------------
    # 1. OT_PTKM_A + OT_PTPL_A (Z + 0.03 m)
    # ------------------------------------------------------------------
    ptkm_chunks, ptkm_records, ptkm_polys = [], [], []
    for idx, f_km in enumerate(bdot_ptkm, start=1):
        for poly in iter_polygons(f_km["geom"], 5.0):
            ptkm_polys.append(poly)
            tris_2d = triangulate_polygon_to_tris_2d(poly, densify_step=45.0)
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
            tris_2d = triangulate_polygon_to_tris_2d(poly, densify_step=45.0)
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
    # 2. Roadside greenery & median islands (tran:AuxiliaryTrafficArea, Z + 0.036 m)
    #    Intersections of OT_PTTR_A (grass) with OT_PTKM_A interior islands / 6m buffer!
    # ------------------------------------------------------------------
    median_chunks, median_records = [], []
    if ptkm_polys:
        ptkm_buf = unary_union(ptkm_polys).buffer(4.0)
        for idx, gf in enumerate(bdot_pttr, start=1):
            g_poly = gf["geom"]
            if not g_poly.intersects(ptkm_buf):
                continue
            # Small grass strips/islands inside or bordered by OT_PTKM_A (<= 4500 m^2)
            inter_g = g_poly.intersection(ptkm_buf)
            for sub in iter_polygons(inter_g, 8.0):
                if sub.area > 6000.0:
                    continue
                tris_2d = triangulate_polygon_to_tris_2d(sub, densify_step=25.0)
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
    # 3. Roads (BDOT10k OT_SKJZ_L) split into individual lanes (`granularity="lane"`)
    # ------------------------------------------------------------------
    raw_roads = []
    osm_enriched_cnt, osm_newer_cnt, bus_lane_cnt = 0, 0, 0
    road_lines_for_az = []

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
            })

    trimmed_roads, intersections = _trim_road_network(raw_roads)

    road_chunks, road_ids, road_cc, lane_mark_chunks = [], [], [], []
    road_meta = []
    road_gml_sections = collections.defaultdict(list)
    total_lane_spaces = 0

    for seg in trimmed_roads:
        pts, normals = compute_polyline_normals(seg["trimmed_line"], densify_step=22.0)
        if len(pts) < 2:
            continue
        lane_plan = _parse_lane_plan(seg)
        n_lanes = len(lane_plan)
        total_lane_spaces += n_lanes
        W = seg["width_m"]
        lw = W / n_lanes
        hw = W / 2.0

        seg_idx = len(road_meta)
        gml_lanes = []

        for li, ln in enumerate(lane_plan):
            # Left edge to right edge across carriageway: +hw -> -hw
            off_l = hw - li * lw
            off_r = hw - (li + 1) * lw
            L_pts, R_pts = offset_strip(pts, normals, off_l, off_r)
            arr = _pack_ribbon_tris(L_pts, R_pts, dem, Z_OFF_SKJZ_ROAD, center_e, center_n)
            if arr is None:
                continue
            ntris = len(arr) // 3
            road_chunks.append(arr)
            road_ids.append(np.full(ntris, seg_idx, dtype=np.uint32))
            # Code 5 = Bus Lane (bright cyan), else road class 0..4!
            cc_val = 5 if ln["is_bus"] else seg["ccode"]
            road_cc.append(np.full(ntris, cc_val, dtype=np.uint8))

            gml_lanes.append({
                "index": li, "func": ln["func"], "direction": ln["direction"],
                "turn": ln["turn"], "L": L_pts, "R": R_pts,
            })

            # Add lane divider dashed line between adjacent lanes (li > 0)
            if li > 0 and n_lanes >= 2:
                div_pts = [(p[0] + n[0] * off_l, p[1] + n[1] * off_l) for p, n in zip(pts, normals)]
                d_segs = np.empty(((len(div_pts) - 1) * 2, 3), dtype=np.float32)
                for i in range(len(div_pts) - 1):
                    a, b = div_pts[i], div_pts[i + 1]
                    d_segs[i * 2] = (a[0] - center_e, dem.sample_nmt(a[0], a[1]) + Z_OFF_LANE_MARK - Z_REF, -(a[1] - center_n))
                    d_segs[i * 2 + 1] = (b[0] - center_e, dem.sample_nmt(b[0], b[1]) + Z_OFF_LANE_MARK - Z_REF, -(b[1] - center_n))
                lane_mark_chunks.append(d_segs)

        road_meta.append({
            "id": f"TRAN_RD_{seg_idx+1:05d}",
            "name": seg["street"], "klasa": seg["klasa"],
            "cc": 5 if any(l["is_bus"] for l in lane_plan) else seg["ccode"],
            "w": seg["width_m"], "mat": seg["material"],
            "lanes": str(n_lanes), "bus": seg["bus_lanes"], "turn": seg["turn_lanes"],
            "oneway": seg["oneway"], "spd": seg["maxspeed"], "bver": seg["bdot_version"][:10],
            "oid": seg["osm_way_id"], "ots": seg["osm_timestamp"][:10],
            "onew": 1 if seg["osm_newer"] else 0, "oapp": seg["osm_applied"],
            "tr": f"{seg['trim_s']}/{seg['trim_e']}",
        })
        road_gml_sections[seg["street"]].append({
            "klasa": seg["klasa"], "material": seg["material"],
            "lanes_meta": seg["lanes"] or str(n_lanes), "bus_lanes": seg["bus_lanes"],
            "maxspeed": seg["maxspeed"], "osm_timestamp": seg["osm_timestamp"],
            "lanes": gml_lanes,
        })

    # Pack tran:Intersection aprons (Z + 0.06 m)
    inter_chunks, inter_ids, inter_meta = [], [], []
    for isec in intersections:
        tris_2d = triangulate_polygon_to_tris_2d(isec["poly"])
        if not tris_2d:
            continue
        arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
        for ti, (pa, pb, pc) in enumerate(tris_2d):
            k = ti * 3
            arr[k] = (pa[0] - center_e, dem.sample_nmt(pa[0], pa[1]) + Z_OFF_SKJZ_ROAD - Z_REF, -(pa[1] - center_n))
            arr[k + 1] = (pc[0] - center_e, dem.sample_nmt(pc[0], pc[1]) + Z_OFF_SKJZ_ROAD - Z_REF, -(pc[1] - center_n))
            arr[k + 2] = (pb[0] - center_e, dem.sample_nmt(pb[0], pb[1]) + Z_OFF_SKJZ_ROAD - Z_REF, -(pb[1] - center_n))
        inter_chunks.append(arr)
        inter_ids.append(np.full(len(tris_2d), len(inter_meta), dtype=np.uint32))
        inter_meta.append({
            "id": isec["gml_id"], "name": isec["name"], "deg": isec["degree"],
            "ce": round(isec["center"][0], 1), "cn": round(isec["center"][1], 1),
        })

    # ------------------------------------------------------------------
    # 4. Footpaths & Dedicated Cycleways (OT_SKRP_L + OSM highway=cycleway, Z + 0.045 m)
    # ------------------------------------------------------------------
    foot_chunks, cycle_chunks = [], []
    foot_count, cycle_count = 0, 0
    for pf in bdot_paths:
        rodzaj = pf["props"].get("rodzaj", "ciąg pieszy")
        is_c = "rower" in rodzaj.lower()
        hw = 1.2 if is_c else 0.9
        for line in iter_lines(pf["geom"], 1.5):
            L_pts, R_pts, _ = polyline_to_ribbon_strips(line, hw, densify_step=28.0)
            arr = _pack_ribbon_tris(L_pts, R_pts, dem, Z_OFF_SKDR_CYCLE, center_e, center_n)
            if arr is not None:
                if is_c:
                    cycle_chunks.append(arr); cycle_count += 1
                else:
                    foot_chunks.append(arr); foot_count += 1

    # Add dedicated OSM cycleways clipped to Mokotów (highlighted cleanly in red-orange at Z + 0.045 m)
    for cw in osm.cycleways:
        g = cw["geom"]
        if not bdot.prep_mokotow.intersects(g):
            continue
        cl = g if bdot.prep_mokotow.contains(g) else g.intersection(bdot.mokotow_poly)
        for line in iter_lines(cl, 2.0):
            L_pts, R_pts, _ = polyline_to_ribbon_strips(line, 1.25, densify_step=24.0)
            arr = _pack_ribbon_tris(L_pts, R_pts, dem, Z_OFF_SKDR_CYCLE + 0.003, center_e, center_n)
            if arr is not None:
                cycle_chunks.append(arr)
                cycle_count += 1

    # ------------------------------------------------------------------
    # 5. Individual Rail/Tram/Subway Tracks (OSM railway=tram|rail|subway clipped to
    #    15m buffer of BDOT10k OT_SKTR_L!) -> ballast + sleepers + double steel rails
    # ------------------------------------------------------------------
    sktr_lines = []
    for tf in bdot_trams:
        for ln in iter_lines(tf["geom"], 1.0):
            sktr_lines.append((ln, tf["props"]))
            road_lines_for_az.append((ln, "OT_SKTR_L"))

    sktr_corridor = unary_union([ln.buffer(15.0) for ln, _ in sktr_lines]) if sktr_lines else None
    tram_chunks, tram_ids, rail_line_chunks, sleeper_line_chunks = [], [], [], []
    track_records = []

    def emit_single_track(line, rw_type, name, src_label, osm_id="", bdot_ver="2025-06-01"):
        pts, normals = compute_polyline_normals(line, densify_step=14.0)
        if len(pts) < 2:
            return
        # Single-track ballast/trackbed width: 2.3 m (half_w = 1.15 m) at Z + 0.09 m
        L_bed, R_bed = offset_strip(pts, normals, 1.15, -1.15)
        arr = _pack_ribbon_tris(L_bed, R_bed, dem, Z_OFF_SKTR_TRACK, center_e, center_n)
        if arr is None:
            return
        t_idx = len(track_records)
        tram_chunks.append(arr)
        tram_ids.append(np.full(len(arr) // 3, t_idx, dtype=np.uint32))

        # Double standard-gauge steel rails (1.435 m gauge -> +/- 0.7175 m) at Z + 0.12 m
        for r_off in (0.7175, -0.7175):
            r_pts = [(p[0] + n[0] * r_off, p[1] + n[1] * r_off) for p, n in zip(pts, normals)]
            segs = np.empty(((len(r_pts) - 1) * 2, 3), dtype=np.float32)
            for i in range(len(r_pts) - 1):
                a, b = r_pts[i], r_pts[i + 1]
                segs[i * 2] = (a[0] - center_e, dem.sample_nmt(a[0], a[1]) + Z_OFF_RAILS - Z_REF, -(a[1] - center_n))
                segs[i * 2 + 1] = (b[0] - center_e, dem.sample_nmt(b[0], b[1]) + Z_OFF_RAILS - Z_REF, -(b[1] - center_n))
            rail_line_chunks.append(segs)

        # Cross-tie sleepers every 2.0 m along each individual track at Z + 0.105 m
        n_sl = max(1, int(line.length / 2.0))
        sl_segs = np.empty((n_sl * 2, 3), dtype=np.float32)
        sl_valid = 0
        for s_i in range(n_sl):
            dist = (s_i + 0.5) * (line.length / n_sl)
            p_c = line.interpolate(dist)
            p_n = line.interpolate(min(line.length, dist + 0.5))
            dx, dy = p_n.x - p_c.x, p_n.y - p_c.y
            ln_d = math.hypot(dx, dy)
            if ln_d < 1e-6:
                continue
            nx, ny = -dy / ln_d, dx / ln_d
            z_s = dem.sample_nmt(p_c.x, p_c.y) + Z_OFF_SLEEPERS - Z_REF
            sl_segs[sl_valid * 2] = (p_c.x + nx * 1.05 - center_e, z_s, -(p_c.y + ny * 1.05 - center_n))
            sl_segs[sl_valid * 2 + 1] = (p_c.x - nx * 1.05 - center_e, z_s, -(p_c.y - ny * 1.05 - center_n))
            sl_valid += 1
        if sl_valid > 0:
            sleeper_line_chunks.append(sl_segs[:sl_valid * 2])

        track_records.append({
            "id": f"TRAN_TRACK_{t_idx+1:04d}",
            "name": name, "rw_type": rw_type, "src": src_label,
            "osm_id": osm_id, "ver": bdot_ver,
            "L": L_bed, "R": R_bed,
        })

    # Clip OSM individual tracks (`railway=tram|rail|subway`, excluding proposed/construction) to 15m OT_SKTR_L corridor
    matched_osm_tracks = []
    if sktr_corridor is not None:
        for orail in osm.rails:
            g = orail["geom"]
            if not bdot.prep_mokotow.intersects(g):
                continue
            cl = g.intersection(sktr_corridor).intersection(bdot.mokotow_poly)
            if cl.is_empty:
                continue
            rw_t = orail["railway_type"]
            nm = orail["tags"].get("name") or (
                "Nitka toru tramwajowego" if rw_t == "tram" else ("Nitka toru kolejowego" if rw_t == "rail" else "Tor metra")
            )
            for ln in iter_lines(cl, 2.0):
                matched_osm_tracks.append(ln)
                emit_single_track(ln, rw_t, nm, "OSM track ∩ OT_SKTR_L (15m)", orail["osm_id"], orail["timestamp"][:10])

    # Fallback: any BDOT10k OT_SKTR_L segment not covered by OSM tracks -> emit parallel 2 tracks
    osm_track_union = unary_union([ln.buffer(4.0) for ln in matched_osm_tracks]) if matched_osm_tracks else None
    for ln, props in sktr_lines:
        rem = ln.difference(osm_track_union) if osm_track_union is not None else ln
        veh = props.get("rodzajPojazduSzynowego", "tramwaj")
        rw_t = "tram" if "tram" in veh.lower() else "rail"
        for sub_ln in iter_lines(rem, 4.0):
            emit_single_track(sub_ln, rw_t, f"Tor {veh} (BDOT10k OT_SKTR_L)", "BDOT10k OT_SKTR_L", "", props.get("wersja", "")[:10])

    # Build STRtree of all road + rail corridors for azimuth alignment of CityFurniture bus/tram stops!
    corridor_geoms = [g for g, _ in road_lines_for_az]
    corridor_types = [t for _, t in road_lines_for_az]
    corridor_tree = STRtree(corridor_geoms) if corridor_geoms else None

    return {
        "ptkm_pos": np.concatenate(ptkm_chunks, axis=0) if ptkm_chunks else np.zeros((0, 3), dtype=np.float32),
        "ptkm_records": ptkm_records,
        "median_pos": np.concatenate(median_chunks, axis=0) if median_chunks else np.zeros((0, 3), dtype=np.float32),
        "median_records": median_records,
        "road_pos": np.concatenate(road_chunks, axis=0) if road_chunks else np.zeros((0, 3), dtype=np.float32),
        "road_ids": np.concatenate(road_ids, axis=0) if road_ids else np.zeros((0,), dtype=np.uint32),
        "road_cc": np.concatenate(road_cc, axis=0) if road_cc else np.zeros((0,), dtype=np.uint8),
        "lane_mark_pos": np.concatenate(lane_mark_chunks, axis=0) if lane_mark_chunks else np.zeros((0, 3), dtype=np.float32),
        "road_meta": road_meta,
        "road_gml_sections": road_gml_sections,
        "inter_pos": np.concatenate(inter_chunks, axis=0) if inter_chunks else np.zeros((0, 3), dtype=np.float32),
        "inter_ids": np.concatenate(inter_ids, axis=0) if inter_ids else np.zeros((0,), dtype=np.uint32),
        "inter_meta": inter_meta,
        "intersections_gml": intersections,
        "foot_pos": np.concatenate(foot_chunks, axis=0) if foot_chunks else np.zeros((0, 3), dtype=np.float32),
        "cycle_pos": np.concatenate(cycle_chunks, axis=0) if cycle_chunks else np.zeros((0, 3), dtype=np.float32),
        "tram_pos": np.concatenate(tram_chunks, axis=0) if tram_chunks else np.zeros((0, 3), dtype=np.float32),
        "tram_ids": np.concatenate(tram_ids, axis=0) if tram_ids else np.zeros((0,), dtype=np.uint32),
        "rail_pos": np.concatenate(rail_line_chunks, axis=0) if rail_line_chunks else np.zeros((0, 3), dtype=np.float32),
        "sleeper_pos": np.concatenate(sleeper_line_chunks, axis=0) if sleeper_line_chunks else np.zeros((0, 3), dtype=np.float32),
        "track_records": track_records,
        "corridor_tree": corridor_tree,
        "corridor_geoms": corridor_geoms,
        "corridor_types": corridor_types,
        "stats": {
            "streets": len(road_gml_sections),
            "road_segments": len(road_meta),
            "lane_traffic_spaces": total_lane_spaces,
            "intersections": len(inter_meta),
            "individual_tracks": len(track_records),
            "footpaths": foot_count,
            "cycleways": cycle_count,
            "ptkm_plazas": len(ptkm_records),
            "green_medians": len(median_records),
            "osm_enriched_roads": osm_enriched_cnt,
            "osm_newer_roads": osm_newer_cnt,
            "bus_lane_segments": bus_lane_cnt,
        },
    }
