"""
Overture Maps (`theme=transportation`: `type=segment` + `type=connector`) local Parquet source.
Reads from `data/cache/overture_mokotow_transport.parquet` (already clipped to Mokotow OT_ADMS_A
and reprojected to EPSG:2180) with zero network access via DuckDB.

Provides:
  - Directional spatial + azimuth (<= 15 deg) matching of Overture `subtype='road'` segments
    to BDOT10k `OT_SKJZ_L` (roads) and `OT_SKRP_L` (footway/cycleway).
  - LRS (`between: [start, end]`) breakpoint extraction across `lanes`, `width_rules`,
    `speed_limits`, `road_surface`, `access_restrictions`, and `road_flags` so `tran:Section`
    segments can be split longitudinally at lane/speed/surface/access transitions.
  - Connector topology graph (`type=connector`) with 5 m matching for `tran:Intersection`
    yielding `overture_id`, incident road count, prohibited transitions, and permitted movements.
"""
import collections
import json
import math
import os

import duckdb
from shapely import wkb as shp_wkb
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from pipeline.config import OVERTURE_PARQUET
from pipeline.geo_utils import line_dir_unit


COS_15_DEG = math.cos(math.radians(15.0))  # 0.9659258...


def _loads_safe(s):
    if not s or s == "null":
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _rule_between(rule):
    bt = rule.get("between") if isinstance(rule, dict) else None
    if isinstance(bt, (list, tuple)) and len(bt) == 2 and bt[0] is not None and bt[1] is not None:
        a, b = float(bt[0]), float(bt[1])
        if a > b:
            a, b = b, a
        return max(0.0, min(1.0, a)), max(0.0, min(1.0, b))
    return 0.0, 1.0


def _active_rule_at(rules, pos):
    if not rules:
        return None
    best = None
    best_span = 2.0
    for r in rules:
        if not isinstance(r, dict):
            continue
        a, b = _rule_between(r)
        if a - 1e-6 <= pos <= b + 1e-6:
            span = b - a
            if span < best_span:
                best_span = span
                best = r
    return best


def _extract_speed_str(rule):
    if not rule:
        return ""
    ms = rule.get("max_speed")
    if isinstance(ms, dict) and ms.get("value") is not None:
        unit = ms.get("unit") or "km/h"
        val = int(round(float(ms["value"])))
        return f"{val} {unit}"
    return ""


def _extract_access_summary(rules, pos):
    if not rules:
        return "", ""
    parts = []
    oneway_hint = ""
    for r in rules:
        if not isinstance(r, dict):
            continue
        a, b = _rule_between(r)
        if not (a - 1e-6 <= pos <= b + 1e-6):
            continue
        at = r.get("access_type") or ""
        w = r.get("when") or {}
        heading = w.get("heading") or ""
        modes = w.get("mode") or []
        if at == "denied" and heading == "backward" and not modes:
            oneway_hint = "forward"
            parts.append("oneway:forward")
        elif at == "denied" and heading == "forward" and not modes:
            oneway_hint = "backward"
            parts.append("oneway:backward")
        elif at and modes:
            parts.append(f"{at}:{'/'.join(str(m) for m in modes[:2])}")
        elif at:
            parts.append(at)
    # Deduplicate preserving order
    uniq = list(dict.fromkeys(parts))
    return "; ".join(uniq[:3]), oneway_hint


def _extract_lanes_int(rule):
    if not rule:
        return None
    if isinstance(rule, dict):
        for k in ("count", "value", "lanes"):
            v = rule.get(k)
            if isinstance(v, (int, float)) and v >= 1:
                return int(round(v))
    return None


def _derive_usage(cls, access_str, flags_str):
    a_low = access_str.lower()
    if "bus" in a_low and ("designated" in a_low or "allowed" in a_low):
        return "bus"
    if cls in ("cycleway",) or "bicycle" in a_low:
        return "bicycle"
    if cls in ("footway", "path", "steps", "pedestrian"):
        return "pedestrian"
    if cls in ("service", "living_street", "track"):
        return "service"
    if "denied:motor_vehicle" in a_low or "denied:vehicle" in a_low:
        return "restricted"
    if "link" in flags_str:
        return "ramp"
    return "car"


class OvertureSource:
    def __init__(self, parquet_path=OVERTURE_PARQUET):
        self.parquet_path = parquet_path
        self.release = ""
        self.road_segments = []
        self.path_segments = []
        self.connectors = []
        self.road_tree = None
        self.path_tree = None
        self.connector_tree = None
        self.connector_incidents = collections.defaultdict(list)
        self.connector_prohibitions = collections.defaultdict(list)
        self._seg_by_id = {}

        if not os.path.exists(parquet_path):
            return
        self._load_parquet(parquet_path)

    def _load_parquet(self, path):
        con = duckdb.connect()
        rows = con.execute(
            """
            SELECT
                id, feature_type, release, subtype, class, subclass, primary_name,
                connectors_json, road_surface_json, road_flags_json,
                speed_limits_json, access_restrictions_json, width_rules_json,
                prohibited_transitions_json, lanes_json, geom_2180_wkb
            FROM read_parquet(?)
            """,
            [path],
        ).fetchall()
        con.close()

        path_classes = {"footway", "path", "steps", "cycleway", "pedestrian", "bridleway"}
        raw_prohibs = []

        for row in rows:
            (
                oid, ftype, rel, subtype, cls, subcls, pname,
                conns_j, surf_j, flags_j, spd_j, acc_j, w_j, prohib_j, lanes_j, wkb_b
            ) = row
            if rel and not self.release:
                self.release = rel
            if not wkb_b:
                continue
            geom = shp_wkb.loads(bytes(wkb_b))
            if ftype == "connector":
                if isinstance(geom, Point):
                    self.connectors.append({"id": oid, "geom": geom, "e": geom.x, "n": geom.y})
                continue

            if subtype != "road" or not isinstance(geom, LineString) or geom.length < 0.5:
                continue

            conns = _loads_safe(conns_j) or []
            surf = _loads_safe(surf_j) or []
            flags = _loads_safe(flags_j) or []
            spd = _loads_safe(spd_j) or []
            acc = _loads_safe(acc_j) or []
            w_rules = _loads_safe(w_j) or []
            prohib = _loads_safe(prohib_j) or []
            lanes_r = _loads_safe(lanes_j) or []

            rec = {
                "id": oid,
                "class": cls or "",
                "subclass": subcls or "",
                "name": pname or "",
                "geom": geom,
                "unit": line_dir_unit(geom),
                "connectors": conns,
                "surface": surf,
                "flags": flags,
                "speed_limits": spd,
                "access": acc,
                "width_rules": w_rules,
                "lanes": lanes_r,
                "prohibited_transitions": prohib,
            }
            self._seg_by_id[oid] = rec

            if cls in path_classes:
                self.path_segments.append(rec)
            else:
                self.road_segments.append(rec)
                # Register connector topology for road intersections
                acc_str, ow = _extract_access_summary(acc, 0.5)
                for c_item in conns:
                    cid = c_item.get("connector_id") if isinstance(c_item, dict) else None
                    if cid:
                        self.connector_incidents[cid].append({
                            "seg_id": oid,
                            "name": pname or cls or "road",
                            "class": cls or "",
                            "at": float(c_item.get("at", 0.0)),
                            "oneway": ow,
                        })
                if prohib:
                    raw_prohibs.append((oid, pname or cls or "road", prohib))

        # Resolve prohibited transitions onto connector_id
        for from_id, from_name, prohib_list in raw_prohibs:
            for pt in prohib_list:
                if not isinstance(pt, dict):
                    continue
                seq = pt.get("sequence") or []
                if not seq or not isinstance(seq[0], dict):
                    continue
                cid = seq[0].get("connector_id")
                to_seg_id = seq[0].get("segment_id")
                if not cid:
                    continue
                to_rec = self._seg_by_id.get(to_seg_id)
                to_name = (to_rec["name"] or to_rec["class"]) if to_rec else (to_seg_id[:8] if to_seg_id else "segment")
                self.connector_prohibitions[cid].append({
                    "from_id": from_id,
                    "from_name": from_name,
                    "to_id": to_seg_id or "",
                    "to_name": to_name,
                    "final_heading": pt.get("final_heading") or "",
                })

        if self.road_segments:
            self.road_tree = STRtree([r["geom"] for r in self.road_segments])
        if self.path_segments:
            self.path_tree = STRtree([r["geom"] for r in self.path_segments])
        if self.connectors:
            self.connector_tree = STRtree([c["geom"] for c in self.connectors])

    def _match_best_segment(self, line, tree, segs, street_hint="", max_dist=14.0):
        if tree is None or line.length < 0.5:
            return None, 1.0
        mid = line.interpolate(0.5, normalized=True)
        cands = tree.query(mid.buffer(max_dist))
        if len(cands) == 0:
            return None, 1.0

        u_b = line_dir_unit(line)
        hint_low = (street_hint or "").lower()
        best, best_sc, best_dot = None, 1e9, 1.0

        for ci in cands:
            rec = segs[int(ci)]
            og = rec["geom"]
            d = og.distance(mid)
            if d > max_dist:
                continue
            # Local tangent of Overture segment near projected midpoint
            proj = og.project(mid)
            p_a = og.interpolate(max(0.0, proj - 2.0))
            p_b = og.interpolate(min(og.length, proj + 2.0))
            dx, dy = p_b.x - p_a.x, p_b.y - p_a.y
            ln = math.hypot(dx, dy)
            u_o = (dx / ln, dy / ln) if ln > 1e-6 else rec["unit"]

            dot = u_b[0] * u_o[0] + u_b[1] * u_o[1]
            # Strict azimuth agreement threshold <= 15 deg (|cos(theta)| >= cos(15 deg))!
            if abs(dot) < COS_15_DEG:
                continue

            # Also verify endpoint proximity so parallel frontage roads aren't confused
            p0 = Point(line.coords[0])
            p1 = Point(line.coords[-1])
            d_avg = (d + min(og.distance(p0), max_dist) + min(og.distance(p1), max_dist)) / 3.0
            nm_o = rec["name"].lower()
            name_pen = 0.0 if (hint_low and nm_o and (hint_low in nm_o or nm_o in hint_low)) else 3.5
            sc = d_avg + name_pen + (1.0 - abs(dot)) * 20.0
            if sc < best_sc:
                best_sc = sc
                best = rec
                best_dot = dot

        return best, best_dot

    def match_road_lrs(self, line, street_hint="", max_dist=14.0):
        """
        Match BDOT10k `OT_SKJZ_L` line to an Overture `subtype='road'` segment (azimuth <= 15 deg),
        project its interval onto Overture's LRS [0, 1], and return longitudinal sub-sections
        split at every Overture `between: [start, end]` attribute change!
        """
        rec, dot = self._match_best_segment(line, self.road_tree, self.road_segments, street_hint, max_dist)
        if rec is None:
            return None

        og = rec["geom"]
        o_len = og.length or 1.0
        s_start = og.project(Point(line.coords[0])) / o_len
        s_end = og.project(Point(line.coords[-1])) / o_len
        reversed_dir = s_end < s_start
        ov_min = max(0.0, min(1.0, min(s_start, s_end)))
        ov_max = max(0.0, min(1.0, max(s_start, s_end)))
        ov_span = ov_max - ov_min

        # Collect all LRS `between: [a, b]` breakpoints inside (ov_min, ov_max)
        # across lanes, width_rules, speed_limits, road_surface, access_restrictions, road_flags
        breaks_ov = {ov_min, ov_max}
        if ov_span > 1e-4:
            for arr in (rec["lanes"], rec["width_rules"], rec["speed_limits"], rec["surface"], rec["access"], rec["flags"]):
                for rule in arr:
                    if not isinstance(rule, dict):
                        continue
                    a, b = _rule_between(rule)
                    if ov_min + 0.02 * ov_span < a < ov_max - 0.02 * ov_span:
                        breaks_ov.add(a)
                    if ov_min + 0.02 * ov_span < b < ov_max - 0.02 * ov_span:
                        breaks_ov.add(b)

        sorted_ov = sorted(breaks_ov)
        # Convert Overture LRS breakpoints to BDOT10k line fractions t in [0, 1]
        if ov_span <= 1e-4 or len(sorted_ov) < 2:
            intervals = [(0.0, 1.0, ov_min, ov_max)]
        else:
            raw_t = []
            for p_ov in sorted_ov:
                t_b = (p_ov - ov_min) / ov_span
                if reversed_dir:
                    t_b = 1.0 - t_b
                raw_t.append((max(0.0, min(1.0, t_b)), p_ov))
            raw_t.sort(key=lambda x: x[0])
            # Merge slivers shorter than 3.5 m along BDOT10k line
            L = line.length
            clean = [raw_t[0]]
            for item in raw_t[1:]:
                if (item[0] - clean[-1][0]) * L >= 3.5 or item is raw_t[-1]:
                    clean.append(item)
            if len(clean) >= 2 and (clean[-1][0] - clean[-2][0]) * L < 3.5 and len(clean) > 2:
                clean.pop(-2)
            intervals = []
            for i in range(len(clean) - 1):
                t0, o0 = clean[i]
                t1, o1 = clean[i + 1]
                if t1 - t0 > 1e-4:
                    intervals.append((t0, t1, min(o0, o1), max(o0, o1)))
            if not intervals:
                intervals = [(0.0, 1.0, ov_min, ov_max)]

        # Evaluate Overture attributes at midpoint of each sub-interval and merge adjacent identical slices
        slices = []
        for t0, t1, o0, o1 in intervals:
            o_mid = 0.5 * (o0 + o1)
            spd_s = _extract_speed_str(_active_rule_at(rec["speed_limits"], o_mid))
            surf_r = _active_rule_at(rec["surface"], o_mid)
            surf_s = (surf_r.get("value") or "") if isinstance(surf_r, dict) else ""
            w_r = _active_rule_at(rec["width_rules"], o_mid)
            w_val = float(w_r["value"]) if (isinstance(w_r, dict) and w_r.get("value") is not None) else None
            lanes_val = _extract_lanes_int(_active_rule_at(rec["lanes"], o_mid))
            acc_s, ow_hint = _extract_access_summary(rec["access"], o_mid)
            fl_r = _active_rule_at(rec["flags"], o_mid)
            fl_vals = fl_r.get("values") if isinstance(fl_r, dict) else None
            flags_s = ",".join(str(x) for x in fl_vals) if isinstance(fl_vals, list) else ""
            usage = _derive_usage(rec["class"], acc_s, flags_s)
            # Traffic travel direction unit vector along matched Overture segment
            # ('forwards' = start -> end; inverted if access_restrictions denies forward & allows backward)
            u_ov = rec["unit"]
            ov_dir_unit = (-u_ov[0], -u_ov[1]) if ow_hint == "backward" else u_ov

            sig = (spd_s, surf_s, w_val, lanes_val, acc_s, flags_s)
            if slices and slices[-1]["_sig"] == sig:
                slices[-1]["t1"] = t1
                slices[-1]["ov_b1"] = round(max(slices[-1]["ov_b1"], o1), 3)
            else:
                slices.append({
                    "_sig": sig,
                    "t0": t0, "t1": t1,
                    "ov_b0": round(o0, 3), "ov_b1": round(o1, 3),
                    "overture_id": rec["id"],
                    "ov_class": rec["class"],
                    "ov_name": rec["name"],
                    "ov_speed": spd_s,
                    "ov_surface": surf_s,
                    "ov_width": round(w_val, 2) if w_val is not None else None,
                    "ov_lanes": lanes_val,
                    "ov_access": acc_s,
                    "ov_oneway": ow_hint,
                    "ov_flags": flags_s,
                    "ov_usage": usage,
                    "ov_dir_unit": ov_dir_unit,
                })

        for sl in slices:
            sl.pop("_sig", None)
        return slices

    def match_path_lrs(self, line, max_dist=10.0):
        """Match BDOT10k `OT_SKRP_L` footpath/cycleway to Overture footway/cycleway (azimuth <= 15 deg)."""
        rec, _ = self._match_best_segment(line, self.path_tree, self.path_segments, "", max_dist)
        if rec is None:
            return None
        surf_r = _active_rule_at(rec["surface"], 0.5)
        surf_s = (surf_r.get("value") or "") if isinstance(surf_r, dict) else ""
        acc_s, _ = _extract_access_summary(rec["access"], 0.5)
        return {
            "overture_id": rec["id"],
            "ov_class": rec["class"],
            "ov_surface": surf_s,
            "ov_access": acc_s,
        }

    def match_connector(self, pt, radius=5.0):
        """Match a trimmed `tran:Intersection` hub to nearest Overture `type=connector` within 5 m."""
        if self.connector_tree is None:
            return None
        cands = self.connector_tree.query(pt.buffer(radius))
        best, best_d = None, 1e9
        for ci in cands:
            c = self.connectors[int(ci)]
            d = c["geom"].distance(pt)
            if d <= radius and d < best_d:
                best_d, best = d, c
        if best is None:
            return None

        cid = best["id"]
        incs = self.connector_incidents.get(cid, [])
        prohibs = self.connector_prohibitions.get(cid, [])
        road_names = list(dict.fromkeys(x["name"] for x in incs if x["name"]))
        oneway_cnt = sum(1 for x in incs if x["oneway"])

        if prohibs:
            prohib_txt = "; ".join(f"zakaz {p['from_name']}->{p['to_name']}" for p in prohibs[:3])
            rel_summary = f"Ograniczone ({len(incs)} wlotów; {prohib_txt})"
        elif oneway_cnt > 0:
            rel_summary = f"Dozwolone zgodnie z kierunkowością ({len(incs)} wlotów, {oneway_cnt} jednokier.)"
        elif incs:
            rel_summary = f"Wszystkie relacje dozwolone ({len(incs)} wlotów: {', '.join(road_names[:3])})"
        else:
            rel_summary = "Węzeł topologiczny Overture (brak ograniczeń skrętu)"

        return {
            "overture_id": cid,
            "dist_m": round(best_d, 2),
            "incident_count": len(incs),
            "prohibited_count": len(prohibs),
            "permitted_relations": rel_summary,
        }
