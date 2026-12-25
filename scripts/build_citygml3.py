"""
Build an OGC CityGML 3.0 compliant 3D city model (.gml) and 3D viewer dataset (scene_data.json)
for the Mokotow corridor clipped strictly to BDOT10k OT_ADMS_A ('Mokotów').

Key architectural rules:
  1. Spatial Scope: Authoritative administrative polygon from BDOT10k OT_ADMS_A ('Mokotów')
     intersected (st_intersection / clip) with the active 600x600m Sobieskiego/Witosa/Idzikowskiego
     corridor (no dependency on data/bbox.py).
  2. Master Geometry = BDOT10k ONLY for buildings (OT_BUBD_A), roads (OT_SKJZ_L), tramways
     (OT_SKTR_L), transport areas/plazas (OT_PTKM_A with interior holes, OT_PTPL_A),
     footpaths/cycleways (OT_SKRP_L), water (OT_PTWP_A, OT_SWRM_L), landuse & plant cover.
  3. OSM is strictly an attribute-only dictionary (lanes, bus_lanes/busway, oneway, maxspeed,
     building name/address) applied ONLY when missing in BDOT10k OR when OSM `timestamp`
     is strictly newer than BDOT10k `koniecWersjiObiektu` / `wersja`.
  4. Strict Z-offset elevation hierarchy relative to GUGiK 1m NMT (PL-EVRF2007-NH):
       - Terrain NMT + Orthophoto:           Z + 0.00 m
       - LandUse / PlantCover (optional):    Z + 0.015 m
       - Transport Areas / Plazas (PTKM/PL): Z + 0.03 m
       - Footpaths / Cycleways (SKRP):       Z + 0.045 m
       - Carriageways (SKJZ) & Junctions:    Z + 0.06 m
       - Tramways (SKTR):                    Z + 0.09 m (rails Z + 0.12 m)
  5. Topological Intersection Trimming: Road ribbons (OT_SKJZ_L) are trimmed back at every
     junction node (degree >= 3 or sharp bend) and connected via exact CityGML 3.0
     `tran:Intersection` apron polygons clipped to OT_PTKM_A so ribbon tips never protrude.
"""
import collections
import datetime
import json
import math
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_esc
import zipfile

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, box
from shapely.ops import substring, unary_union
from shapely.strtree import STRtree

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXT_DIR = os.path.join(ROOT_DIR, "data", "external")
OUT_DIR = os.path.join(ROOT_DIR, "output")
VIEWER_DIR = os.path.join(ROOT_DIR, "viewer")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(VIEWER_DIR, exist_ok=True)

# Active 600x600m working corridor inside OT_ADMS_A['Mokotów']
CORRIDOR_E0, CORRIDOR_E1 = 639500.0, 640100.0
CORRIDOR_N0, CORRIDOR_N1 = 482200.0, 482800.0

# Rigid Z-offset hierarchy above NMT (eliminates Z-fighting)
Z_OFF_TERRAIN = 0.00
Z_OFF_LANDUSE = 0.015
Z_OFF_PTKM = 0.03
Z_OFF_FOOTPATH = 0.045
Z_OFF_ROAD = 0.06
Z_OFF_ROAD_MARK = 0.072
Z_OFF_TRAM = 0.09
Z_OFF_TRAM_RAIL = 0.12

Z_REF = 82.0
CREATION_DATE = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
SRS_NAME = "urn:ogc:def:crs,crs:EPSG::2180,crs:EPSG::9651"
GML_NS = "http://www.opengis.net/gml/3.2"
OT_NS = "urn:gugik:specyfikacje:gmlas:bazaDanychObiektowTopograficznych10k:2.0"
NS = {"gml": GML_NS, "ot": OT_NS}


# ---------------------------------------------------------------------------
# Coordinate, Date & Raster Utilities
# ---------------------------------------------------------------------------
def parse_iso_dt(s):
    if not s:
        return None
    s = s.strip()
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt
    except Exception:
        return None


def wgs84_to_2180(lat, lon):
    a = 6378137.0
    f = 1.0 / 298.257222101
    e2 = 2 * f - f * f
    ep2 = e2 / (1 - e2)
    k0 = 0.9993
    phi = math.radians(lat)
    lam = math.radians(lon)
    lam0 = math.radians(19.0)
    N = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    T = math.tan(phi) ** 2
    C = ep2 * math.cos(phi) ** 2
    A = math.cos(phi) * (lam - lam0)
    M = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * math.sin(2 * phi)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * math.sin(4 * phi)
        - (35 * e2**3 / 3072) * math.sin(6 * phi)
    )
    E = 500000.0 + k0 * N * (
        A
        + (1 - T + C) * A**3 / 6.0
        + (5 - 18 * T + T**2 + 72 * C - 58 * ep2) * A**5 / 120.0
    )
    No = -5300000.0 + k0 * (
        M
        + N
        * math.tan(phi)
        * (
            A**2 / 2.0
            + (5 - T + 9 * C + 4 * C**2) * A**4 / 24.0
            + (61 - 58 * T + T**2 + 600 * C - 330 * ep2) * A**6 / 720.0
        )
    )
    return E, No


class RasterGrid:
    def __init__(self, path):
        self.hdr = {}
        data_start = 0
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for i, ln in enumerate(lines[:10]):
            parts = ln.split()
            if len(parts) == 2 and parts[0][0].isalpha():
                self.hdr[parts[0].lower()] = float(parts[1])
                data_start = i + 1
            else:
                break
        self.grid = np.loadtxt(lines[data_start:], dtype=np.float64)
        self.nrows, self.ncols = self.grid.shape
        self.xll = self.hdr["xllcorner"]
        self.yll = self.hdr["yllcorner"]
        self.dx = self.hdr.get("dx", self.hdr.get("cellsize", 1.0))
        self.dy = self.hdr.get("dy", self.hdr.get("cellsize", 1.0))

    def sample(self, e, n):
        fx = (e - self.xll) / self.dx - 0.5
        fy = self.nrows - 1 - ((n - self.yll) / self.dy - 0.5)
        fx = max(0.0, min(self.ncols - 1.0001, fx))
        fy = max(0.0, min(self.nrows - 1.0001, fy))
        c0 = int(math.floor(fx))
        r0 = int(math.floor(fy))
        c1 = min(c0 + 1, self.ncols - 1)
        r1 = min(r0 + 1, self.nrows - 1)
        tx = fx - c0
        ty = fy - r0
        v00 = self.grid[r0, c0]
        v10 = self.grid[r0, c1]
        v01 = self.grid[r1, c0]
        v11 = self.grid[r1, c1]
        return float(
            (1 - tx) * (1 - ty) * v00
            + tx * (1 - ty) * v10
            + (1 - tx) * ty * v01
            + tx * ty * v11
        )


# ---------------------------------------------------------------------------
# Shapely Geometry Extraction, Clipping & Triangulation Helpers
# ---------------------------------------------------------------------------
def parse_poslist(text):
    nums = [float(x) for x in text.split()]
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]


def iter_polygons(geom):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        if geom.area > 0.25:
            yield geom
    elif isinstance(geom, MultiPolygon):
        for g in geom.geoms:
            if g.area > 0.25:
                yield g
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from iter_polygons(g)


def iter_lines(geom):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        if geom.length > 0.3:
            yield geom
    elif isinstance(geom, MultiLineString):
        for g in geom.geoms:
            if g.length > 0.3:
                yield g
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from iter_lines(g)


def orient_ccw_ring(coords):
    """Return open list of CCW 2D coordinates (without duplicate closing vertex)."""
    pts = list(coords)
    if len(pts) > 1 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        pts = pts[:-1]
    cleaned = []
    for p in pts:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 0.02:
            cleaned.append((float(p[0]), float(p[1])))
    if len(cleaned) > 1 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) < 0.02:
        cleaned.pop()
    if len(cleaned) < 3:
        return []
    # Signed area
    a = sum(
        cleaned[i][0] * cleaned[(i + 1) % len(cleaned)][1]
        - cleaned[(i + 1) % len(cleaned)][0] * cleaned[i][1]
        for i in range(len(cleaned))
    )
    if a < 0:
        cleaned.reverse()
    return cleaned


def triangulate_shapely_polygon(poly, z_fn_or_const, center_e, center_n, densify_step=None):
    """
    Triangulate any Shapely Polygon (including polygons with interior holes like OT_PTKM_A!)
    using GEOS constrained_delaunay_triangles, returning indexed (verts_local, tris).
    Optionally densifies edges so large draped polygons follow the NMT terrain smoothly!
    """
    p_use = poly
    if not p_use.is_valid:
        p_use = p_use.buffer(0)
    if p_use.is_empty:
        return [], []
    if densify_step is not None and densify_step > 0:
        p_use = shapely.segmentize(p_use, max_segment_length=densify_step)

    # Ensure we handle MultiPolygon after buffer(0)
    verts = []
    vert_map = {}
    tris = []

    def get_vidx(e, n):
        key = (round(e, 2), round(n, 2))
        idx = vert_map.get(key)
        if idx is None:
            z = z_fn_or_const(e, n) if callable(z_fn_or_const) else z_fn_or_const
            idx = len(verts)
            verts.append([round(e - center_e, 3), round(z - Z_REF, 3), round(-(n - center_n), 3)])
            vert_map[key] = idx
        return idx

    for sub in iter_polygons(p_use):
        try:
            cdt = shapely.constrained_delaunay_triangles(sub)
        except Exception:
            cdt = shapely.constrained_delaunay_triangles(sub.buffer(0))
        for tri in cdt.geoms:
            coords = list(tri.exterior.coords)
            if len(coords) < 4:
                continue
            pts = coords[:3]
            # Ensure CCW in (E, N)
            area2 = (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1]) - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0])
            if abs(area2) < 1e-6:
                continue
            if area2 < 0:
                pts = [pts[0], pts[2], pts[1]]
            i0 = get_vidx(pts[0][0], pts[0][1])
            i1 = get_vidx(pts[1][0], pts[1][1])
            i2 = get_vidx(pts[2][0], pts[2][1])
            if i0 != i1 and i1 != i2 and i2 != i0:
                tris.append([i0, i1, i2])
    return verts, tris


def polyline_to_ribbon_polygon(line, half_width, densify_step=8.0):
    """Build a clean mitered ribbon Polygon + left/right strips for a LineString."""
    line_d = shapely.segmentize(line, max_segment_length=densify_step)
    pts = list(line_d.coords)
    # Deduplicate consecutive close vertices
    clean = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 0.15:
            clean.append(p)
    if len(clean) < 2:
        return None, [], []
    left_pts = []
    right_pts = []
    n = len(clean)
    for i in range(n):
        if i == 0:
            dx, dy = clean[1][0] - clean[0][0], clean[1][1] - clean[0][1]
        elif i == n - 1:
            dx, dy = clean[-1][0] - clean[-2][0], clean[-1][1] - clean[-2][1]
        else:
            dx1, dy1 = clean[i][0] - clean[i - 1][0], clean[i][1] - clean[i - 1][1]
            l1 = math.hypot(dx1, dy1) or 1.0
            dx2, dy2 = clean[i + 1][0] - clean[i][0], clean[i + 1][1] - clean[i][1]
            l2 = math.hypot(dx2, dy2) or 1.0
            dx, dy = dx1 / l1 + dx2 / l2, dy1 / l1 + dy2 / l2
        ln = math.hypot(dx, dy)
        nx, ny = (0.0, 1.0) if ln < 1e-9 else (-dy / ln, dx / ln)
        left_pts.append((clean[i][0] + nx * half_width, clean[i][1] + ny * half_width))
        right_pts.append((clean[i][0] - nx * half_width, clean[i][1] - ny * half_width))
    poly = Polygon(left_pts + list(reversed(right_pts)))
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly, left_pts, right_pts


# ---------------------------------------------------------------------------
# BDOT10k Loader with Full Exterior + Interior Holes & ST_Intersection Clipping
# ---------------------------------------------------------------------------
def load_mokotow_adms(zf):
    root = ET.fromstring(zf.read("PL.PZGiK.330.1465/BDOT10k/PL.PZGiK.330.1465__OT_ADMS_A.xml"))
    for fm in root.findall("gml:featureMember", NS):
        f = list(fm)[0]
        if f.findtext("ot:nazwa", "", NS) == "Mokotów":
            ext = parse_poslist(f.find(".//gml:exterior//gml:posList", NS).text)
            holes = [parse_poslist(pl.text) for pl in f.findall(".//gml:interior//gml:posList", NS) if pl.text]
            poly = Polygon(ext, holes)
            if not poly.is_valid:
                poly = poly.buffer(0)
            meta = {
                "lokalnyId": f.findtext("ot:lokalnyId", "", NS),
                "wersja": f.findtext("ot:wersja", "", NS),
                "nazwa": "Mokotów",
                "area_km2": round(poly.area / 1e6, 2),
                "vertices": len(ext),
            }
            return poly, meta
    raise RuntimeError("Mokotów polygon not found in OT_ADMS_A!")


def load_bdot_clipped(zf, layer, clip_poly):
    """
    Parse BDOT10k XML layer (supporting Polygon with interior holes, Curve/LineString, Point)
    and perform genuine GEOS st_intersection against `clip_poly` (derived from OT_ADMS_A Mokotów).
    """
    fname = f"PL.PZGiK.330.1465/BDOT10k/PL.PZGiK.330.1465__{layer}.xml"
    if fname not in zf.namelist():
        return []
    e0, n0, e1, n1 = clip_poly.bounds
    root = ET.fromstring(zf.read(fname))
    features = []
    for fm in root.findall("gml:featureMember", NS):
        feat = list(fm)[0]
        gid = feat.attrib.get(f"{{{GML_NS}}}id", "")
        props = {}
        geom = None
        for child in feat:
            tag = child.tag.split("}")[-1]
            if tag == "geometria":
                poly_el = child.find(".//gml:Polygon", NS)
                curve_el = child.find(".//gml:Curve", NS)
                line_el = child.find(".//gml:LineString", NS)
                pt_el = child.find(".//gml:Point", NS)
                if poly_el is not None:
                    ext_pl = poly_el.find(".//gml:exterior//gml:posList", NS)
                    if ext_pl is None or not ext_pl.text:
                        continue
                    ext_pts = parse_poslist(ext_pl.text)
                    es = [p[0] for p in ext_pts]
                    ns_ = [p[1] for p in ext_pts]
                    if max(es) < e0 or min(es) > e1 or max(ns_) < n0 or min(ns_) > n1:
                        continue
                    # Only include interior holes whose bbox overlaps clip_poly! (HUGE speed win on OT_PTKM_A's 1267 holes)
                    holes = []
                    for ipl in poly_el.findall(".//gml:interior//gml:posList", NS):
                        if not ipl.text:
                            continue
                        hpts = parse_poslist(ipl.text)
                        hes = [p[0] for p in hpts]
                        hns = [p[1] for p in hpts]
                        if not (max(hes) < e0 or min(hes) > e1 or max(hns) < n0 or min(hns) > n1):
                            if len(hpts) >= 4:
                                holes.append(hpts)
                    g = Polygon(ext_pts, holes)
                    if not g.is_valid:
                        g = g.buffer(0)
                    geom = g
                elif curve_el is not None:
                    pts_all = []
                    for pl in curve_el.findall(".//gml:posList", NS):
                        if pl.text:
                            seg = parse_poslist(pl.text)
                            if pts_all and seg and math.hypot(pts_all[-1][0] - seg[0][0], pts_all[-1][1] - seg[0][1]) < 0.05:
                                pts_all.extend(seg[1:])
                            else:
                                pts_all.extend(seg)
                    if len(pts_all) >= 2:
                        es = [p[0] for p in pts_all]
                        ns_ = [p[1] for p in pts_all]
                        if max(es) < e0 or min(es) > e1 or max(ns_) < n0 or min(ns_) > n1:
                            continue
                        geom = LineString(pts_all)
                elif line_el is not None:
                    pl = line_el.find(".//gml:posList", NS)
                    if pl is not None and pl.text:
                        pts = parse_poslist(pl.text)
                        if len(pts) >= 2:
                            geom = LineString(pts)
                elif pt_el is not None:
                    pos = pt_el.find(".//gml:pos", NS)
                    if pos is not None and pos.text:
                        p = parse_poslist(pos.text)[0]
                        if e0 <= p[0] <= e1 and n0 <= p[1] <= n1:
                            geom = Point(p)
            elif child.text and child.text.strip():
                props[tag] = child.text.strip()
        if geom is None or geom.is_empty:
            continue
        # Genuine ST_Intersection clip to OT_ADMS_A['Mokotów'] ∩ active corridor!
        try:
            clipped = geom.intersection(clip_poly)
        except Exception:
            clipped = geom.buffer(0).intersection(clip_poly)
        if clipped.is_empty:
            continue
        features.append({"id": gid, "geom": clipped, "props": props})
    return features


# ---------------------------------------------------------------------------
# OSM Attribute-Only Dictionary (with Timestamps)
# ---------------------------------------------------------------------------
def load_osm_attribute_dictionary():
    """
    Load OSM ways ONLY as an attribute lookup dictionary (with ISO modification timestamps).
    NEVER generates road, railway, plaza, or building geometry!
    """
    with open(os.path.join(EXT_DIR, "osm_mokotow_meta.json"), "r", encoding="utf-8") as f:
        osm = json.load(f)

    nodes = {}
    for el in osm["elements"]:
        if el["type"] == "node":
            e, n = wgs84_to_2180(el["lat"], el["lon"])
            nodes[el["id"]] = {"e": e, "n": n, "tags": el.get("tags", {}), "timestamp": el.get("timestamp", "")}

    road_entries = []
    rail_entries = []
    bldg_entries = []
    point_trees = []
    point_furniture = []

    for nid, nd in nodes.items():
        tags = nd["tags"]
        if not tags:
            continue
        pt = Point(nd["e"], nd["n"])
        if tags.get("natural") == "tree":
            point_trees.append({"id": f"osm_node_{nid}", "geom": pt, "tags": tags, "timestamp": nd["timestamp"]})
        elif tags.get("highway") == "street_lamp":
            point_furniture.append({"id": f"osm_lamp_{nid}", "kind": "street_lamp", "geom": pt, "tags": tags})
        elif tags.get("power") == "catenary_mast":
            point_furniture.append({"id": f"osm_mast_{nid}", "kind": "catenary_mast", "geom": pt, "tags": tags})

    for el in osm["elements"]:
        if el["type"] != "way":
            continue
        tags = el.get("tags", {})
        if not tags:
            continue
        pts = [(nodes[nid]["e"], nodes[nid]["n"]) for nid in el.get("nodes", []) if nid in nodes]
        if len(pts) < 2:
            continue
        rec = {
            "osm_id": f"way/{el['id']}",
            "timestamp": el.get("timestamp", ""),
            "dt": parse_iso_dt(el.get("timestamp", "")),
            "version": el.get("version", ""),
            "tags": tags,
        }
        if "highway" in tags:
            rec["geom"] = LineString(pts)
            road_entries.append(rec)
        if "railway" in tags:
            rec["geom"] = LineString(pts)
            rail_entries.append(rec)
        if "building" in tags and len(pts) >= 4:
            p = Polygon(pts)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty:
                rec["geom"] = p
                bldg_entries.append(rec)

    return {
        "roads": road_entries,
        "road_tree": STRtree([r["geom"] for r in road_entries]) if road_entries else None,
        "rails": rail_entries,
        "rail_tree": STRtree([r["geom"] for r in rail_entries]) if rail_entries else None,
        "buildings": bldg_entries,
        "bldg_tree": STRtree([b["geom"] for b in bldg_entries]) if bldg_entries else None,
        "trees": point_trees,
        "furniture": point_furniture,
    }


def line_dir_unit(line):
    c0, c1 = line.coords[0], line.coords[-1]
    dx, dy = c1[0] - c0[0], c1[1] - c0[1]
    ln = math.hypot(dx, dy)
    return (dx / ln, dy / ln) if ln > 1e-6 else (1.0, 0.0)


def enrich_bdot_road_from_osm(bdot_line, bdot_props, osm_dict):
    """
    Match a BDOT10k OT_SKJZ_L segment against the OSM road dictionary and merge attributes ONLY if:
      (a) attribute is missing in BDOT10k (lanes, bus_lanes/busway, oneway, maxspeed, turn:lanes), OR
      (b) OSM way `timestamp` > BDOT10k `koniecWersjiObiektu` / `wersja`.
    """
    bdot_ver_str = (
        bdot_props.get("koniecWersjiObiektu")
        or bdot_props.get("wersja")
        or bdot_props.get("poczatekWersjiObiektu")
        or ""
    )
    bdot_dt = parse_iso_dt(bdot_ver_str)

    # Start with BDOT10k authoritative attributes
    cecha = bdot_props.get("ulicaCecha", "")
    n1 = bdot_props.get("ulicaNazwa1", "")
    n2 = bdot_props.get("ulicaNazwa2", "")
    bdot_street = " ".join(x for x in [cecha, n2, n1] if x).strip()
    bdot_material = bdot_props.get("materialNawierzchni", "")
    bdot_width = bdot_props.get("szerokoscNawierzchni", "")

    res = {
        "street": bdot_street or "Droga bez nazwy (BDOT10k)",
        "material": bdot_material or "masa bitumiczna",
        "width_bdot": float(bdot_width) if bdot_width else None,
        "lanes": "",
        "lanes_forward": "",
        "lanes_backward": "",
        "bus_lanes": "",
        "oneway": "",
        "maxspeed": "",
        "turn_lanes": "",
        "bdot_version": bdot_ver_str,
        "osm_way_id": "",
        "osm_timestamp": "",
        "osm_newer_than_bdot": False,
        "osm_applied_attrs": [],
        "bdot_kept_attrs": [],
    }

    if not osm_dict["road_tree"]:
        return res

    # Spatial candidate search within 14m buffer
    cand_idxs = osm_dict["road_tree"].query(bdot_line.buffer(14.0))
    u_b = line_dir_unit(bdot_line)
    mid_b = bdot_line.interpolate(0.5, normalized=True)

    best_rec = None
    best_score = 1e9
    for ci in cand_idxs:
        rec = osm_dict["roads"][int(ci)]
        hw_type = rec["tags"].get("highway", "")
        if hw_type in ("footway", "cycleway", "path", "steps", "pedestrian", "track"):
            continue
        dist = rec["geom"].distance(mid_b)
        if dist > 14.0:
            continue
        # Direction alignment (parallel check)
        u_o = line_dir_unit(rec["geom"])
        cos_a = abs(u_b[0] * u_o[0] + u_b[1] * u_o[1])
        if cos_a < 0.72 and bdot_line.length > 8.0:
            continue
        # Name match bonus
        osm_nm = rec["tags"].get("name", "").lower()
        name_pen = 0.0 if (n1 and n1.lower() in osm_nm) else 4.0
        score = dist + name_pen + (1.0 - cos_a) * 6.0
        if score < best_score:
            best_score = score
            best_rec = rec

    if best_rec is None:
        return res

    tags = best_rec["tags"]
    osm_dt = best_rec["dt"]
    osm_newer = bool(osm_dt and bdot_dt and osm_dt > bdot_dt)
    res["osm_way_id"] = best_rec["osm_id"]
    res["osm_timestamp"] = best_rec["timestamp"]
    res["osm_newer_than_bdot"] = osm_newer

    # 1. Attributes MISSING in BDOT10k schema -> always enrich from OSM dictionary
    bus_val = (
        tags.get("busway")
        or tags.get("busway:right")
        or tags.get("busway:left")
        or tags.get("bus:lanes")
        or tags.get("bus:lanes:forward")
        or tags.get("bus:lanes:backward")
        or tags.get("psv:lanes")
        or tags.get("psv:lanes:forward")
        or tags.get("psv:lanes:backward")
        or tags.get("lanes:bus")
        or tags.get("lanes:psv")
        or ""
    )
    missing_fields = [
        ("lanes", tags.get("lanes", "")),
        ("lanes_forward", tags.get("lanes:forward", "")),
        ("lanes_backward", tags.get("lanes:backward", "")),
        ("bus_lanes", bus_val),
        ("oneway", tags.get("oneway", "")),
        ("maxspeed", tags.get("maxspeed", "")),
        ("turn_lanes", tags.get("turn:lanes", "") or tags.get("turn:lanes:forward", "")),
    ]
    for k, v in missing_fields:
        if v:
            res[k] = v
            res["osm_applied_attrs"].append(f"{k}(missing_in_bdot)")

    # 2. Attributes PRESENT in BDOT10k -> overwrite ONLY if missing in BDOT10k OR OSM timestamp > BDOT10k version
    if tags.get("name"):
        if not bdot_street:
            res["street"] = tags["name"]
            res["osm_applied_attrs"].append("street(missing_in_bdot)")
        elif osm_newer:
            res["street"] = tags["name"]
            res["osm_applied_attrs"].append("street(osm_newer)")
        else:
            res["bdot_kept_attrs"].append("street")

    if tags.get("surface"):
        if not bdot_material:
            res["material"] = tags["surface"]
            res["osm_applied_attrs"].append("material(missing_in_bdot)")
        elif osm_newer:
            res["material"] = f"{tags['surface']} (OSM>{bdot_ver_str[:10]})"
            res["osm_applied_attrs"].append("material(osm_newer)")
        else:
            res["bdot_kept_attrs"].append("material")

    if tags.get("width"):
        try:
            osm_w = float(re.sub(r"[^0-9.]", "", tags["width"]))
            if res["width_bdot"] is None:
                res["width_bdot"] = osm_w
                res["osm_applied_attrs"].append("width(missing_in_bdot)")
            elif osm_newer:
                res["width_bdot"] = osm_w
                res["osm_applied_attrs"].append("width(osm_newer)")
            else:
                res["bdot_kept_attrs"].append("width")
        except ValueError:
            pass

    return res


def enrich_bdot_bldg_from_osm(bdot_poly, bdot_props, osm_dict):
    """Attribute-only enrichment for BDOT10k OT_BUBD_A buildings with timestamp check."""
    bdot_ver_str = (
        bdot_props.get("koniecWersjiObiektu")
        or bdot_props.get("wersja")
        or bdot_props.get("poczatekWersjiObiektu")
        or ""
    )
    bdot_dt = parse_iso_dt(bdot_ver_str)
    out = {
        "osm_id": "",
        "osm_timestamp": "",
        "osm_newer_than_bdot": False,
        "osm_name": "",
        "address": "",
        "roof_shape": "flat",
        "condition": "functional",
        "osm_applied_attrs": [],
    }
    if not osm_dict["bldg_tree"]:
        return out
    cands = osm_dict["bldg_tree"].query(bdot_poly)
    best = None
    best_ov = 0.0
    for ci in cands:
        rec = osm_dict["buildings"][int(ci)]
        ov = bdot_poly.intersection(rec["geom"]).area
        if ov > best_ov:
            best_ov = ov
            best = rec
    if best is None or best_ov < 4.0:
        return out

    tags = best["tags"]
    osm_dt = best["dt"]
    osm_newer = bool(osm_dt and bdot_dt and osm_dt > bdot_dt)
    out["osm_id"] = best["osm_id"]
    out["osm_timestamp"] = best["timestamp"]
    out["osm_newer_than_bdot"] = osm_newer

    if tags.get("name"):
        out["osm_name"] = tags["name"]
        out["osm_applied_attrs"].append("name(missing_in_bdot)")
    addr = " ".join(x for x in [tags.get("addr:street", ""), tags.get("addr:housenumber", "")] if x)
    if addr:
        out["address"] = addr
        out["osm_applied_attrs"].append("address(missing_in_bdot)")
    if tags.get("roof:shape"):
        out["roof_shape"] = tags["roof:shape"]
        out["osm_applied_attrs"].append("roof_shape(missing_in_bdot)")
    if tags.get("building") == "construction":
        out["condition"] = "underConstruction"
        out["osm_applied_attrs"].append("condition(missing_in_bdot)")
    return out


# ---------------------------------------------------------------------------
# Topological Road Network Trimming at Junctions (tran:Intersection)
# ---------------------------------------------------------------------------
def build_trimmed_road_network(raw_segments, ptkm_union):
    """
    Build a topological graph of BDOT10k OT_SKJZ_L road segments, detect every
    junction node (degree >= 3 or sharp bend/width change), trim incident road
    ribbons back from the junction node so rectangular ribbon ends NEVER protrude,
    and construct exact `tran:Intersection` hub polygons connecting all trimmed
    branch edges seamlessly!
    """
    SNAP = 0.65  # meters

    def snap_key(pt):
        return (int(round(pt[0] / SNAP)), int(round(pt[1] / SNAP)))

    # Map snapped node key -> exact representative coordinate & incident branches
    node_coords = {}
    node_branches = collections.defaultdict(list)  # key -> list of (seg_idx, end_which: 0=start/1=end, unit_out_vec, half_w)

    for idx, seg in enumerate(raw_segments):
        coords = list(seg["line"].coords)
        if len(coords) < 2:
            continue
        p_start, p_next = coords[0], coords[1]
        p_prev, p_end = coords[-2], coords[-1]
        k0 = snap_key(p_start)
        k1 = snap_key(p_end)
        node_coords.setdefault(k0, p_start)
        node_coords.setdefault(k1, p_end)

        # Outgoing unit vector from start node
        d0 = math.hypot(p_next[0] - p_start[0], p_next[1] - p_start[1]) or 1.0
        u0 = ((p_next[0] - p_start[0]) / d0, (p_next[1] - p_start[1]) / d0)
        # Outgoing unit vector from end node (pointing back along segment)
        d1 = math.hypot(p_prev[0] - p_end[0], p_prev[1] - p_end[1]) or 1.0
        u1 = ((p_prev[0] - p_end[0]) / d1, (p_prev[1] - p_end[1]) / d1)

        node_branches[k0].append((idx, 0, u0, seg["half_w"]))
        node_branches[k1].append((idx, 1, u1, seg["half_w"]))

    # Determine trim setback at start and end of each segment
    trim_start = [0.0] * len(raw_segments)
    trim_end = [0.0] * len(raw_segments)
    junction_nodes = {}  # node_key -> info

    for nkey, branches in node_branches.items():
        deg = len(branches)
        is_junction = deg >= 3
        if deg == 2:
            (_, _, u0, w0), (_, _, u1, w1) = branches
            dot = max(-1.0, min(1.0, u0[0] * u1[0] + u0[1] * u1[1]))
            # Straight continuation has dot ~ -1; bend > 28 deg or width step > 1.5m triggers clean miter trim
            if dot > -0.88 or abs(w0 - w1) > 1.5:
                is_junction = True
        if not is_junction:
            continue

        max_w = max(b[3] for b in branches)
        junction_nodes[nkey] = {"coord": node_coords[nkey], "branches": branches, "max_w": max_w, "deg": deg}

        for (seg_idx, end_which, ui, wi) in branches:
            seg_len = raw_segments[seg_idx]["line"].length
            req = wi * 0.55
            for (other_idx, _, uj, wj) in branches:
                if other_idx == seg_idx:
                    continue
                dot = max(-1.0, min(1.0, ui[0] * uj[0] + ui[1] * uj[1]))
                sin_t = math.sqrt(max(0.0, 1.0 - dot * dot))
                if sin_t > 0.25:
                    # Distance along branch i where its edge clears branch j's edge
                    d_clear = (wj + wi * abs(dot)) / sin_t
                    req = max(req, min(d_clear, max_w * 1.45))
                else:
                    req = max(req, max_w * 0.8)
            # Never trim more than 44% of a segment's length
            setback = min(req, seg_len * 0.44, 15.0)
            if end_which == 0:
                trim_start[seg_idx] = max(trim_start[seg_idx], setback)
            else:
                trim_end[seg_idx] = max(trim_end[seg_idx], setback)

    # Apply trims to each segment and record exact trimmed boundary corner points at each junction
    junction_ring_pts = collections.defaultdict(list)  # nkey -> [(angle, (e, n)), ...]
    trimmed_segments = []

    for idx, seg in enumerate(raw_segments):
        line = seg["line"]
        L = line.length
        ts = trim_start[idx]
        te = trim_end[idx]
        if ts + te >= L - 0.5:
            # Very short interior junction link: absorbed directly into the intersection apron!
            ts = min(ts, L * 0.48)
            te = min(te, L * 0.48)
            sub_line = None
        else:
            sub_line = substring(line, ts, L - te)

        # Record left/right boundary points at junction ends for exact Intersection polygon assembly
        coords = list(line.coords)
        k0 = snap_key(coords[0])
        k1 = snap_key(coords[-1])
        hw = seg["half_w"]

        if k0 in junction_nodes:
            vc = junction_nodes[k0]["coord"]
            pt_t = line.interpolate(min(ts, L * 0.48))
            pt_n = line.interpolate(min(ts + 0.5, L))
            dx, dy = pt_n.x - pt_t.x, pt_n.y - pt_t.y
            ln = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / ln, dx / ln
            for p_edge in ((pt_t.x + nx * hw, pt_t.y + ny * hw), (pt_t.x - nx * hw, pt_t.y - ny * hw)):
                ang = math.atan2(p_edge[1] - vc[1], p_edge[0] - vc[0])
                junction_ring_pts[k0].append((ang, p_edge))

        if k1 in junction_nodes:
            vc = junction_nodes[k1]["coord"]
            pt_t = line.interpolate(max(0.0, L - min(te, L * 0.48)))
            pt_p = line.interpolate(max(0.0, L - min(te + 0.5, L)))
            dx, dy = pt_t.x - pt_p.x, pt_t.y - pt_p.y
            ln = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / ln, dx / ln
            for p_edge in ((pt_t.x + nx * hw, pt_t.y + ny * hw), (pt_t.x - nx * hw, pt_t.y - ny * hw)):
                ang = math.atan2(p_edge[1] - vc[1], p_edge[0] - vc[0])
                junction_ring_pts[k1].append((ang, p_edge))

        if sub_line is None or sub_line.length < 0.6:
            continue

        poly, left_pts, right_pts = polyline_to_ribbon_polygon(sub_line, hw, densify_step=7.0)
        if poly is None or poly.is_empty:
            continue

        # If this road lies inside OT_PTKM_A, clip softly to OT_PTKM_A + 0.5m so edges never jut outside road corridor
        if ptkm_union is not None and not ptkm_union.is_empty:
            if poly.intersects(ptkm_union) and poly.intersection(ptkm_union).area > 0.55 * poly.area:
                clipped_p = poly.intersection(ptkm_union.buffer(0.45))
                if not clipped_p.is_empty and clipped_p.area > 1.0:
                    poly = clipped_p

        seg_out = dict(seg)
        seg_out["trimmed_line"] = sub_line
        seg_out["ribbon_poly"] = poly
        seg_out["trim_start_m"] = round(ts, 2)
        seg_out["trim_end_m"] = round(te, 2)
        trimmed_segments.append(seg_out)

    # Assemble clean tran:Intersection polygons at every junction node (deg >= 3 or sharp bend)
    intersections = []
    for j_idx, (nkey, jinfo) in enumerate(junction_nodes.items(), start=1):
        ring_items = junction_ring_pts.get(nkey, [])
        if len(ring_items) < 3:
            continue
        ring_items.sort(key=lambda x: x[0])
        pts = [p for _, p in ring_items]
        # Build star polygon around node center (always simple when sorted by angle around center!)
        jpoly = Polygon(pts)
        if not jpoly.is_valid:
            jpoly = jpoly.buffer(0)
        if jpoly.is_empty or jpoly.area < 2.0:
            continue
        # Clip cleanly to OT_PTKM_A + 0.5m if covered
        if ptkm_union is not None and not ptkm_union.is_empty and jpoly.intersects(ptkm_union):
            jp2 = jpoly.intersection(ptkm_union.buffer(0.45))
            if not jp2.is_empty and jp2.area > 1.5:
                jpoly = jp2

        streets_here = sorted({raw_segments[b[0]]["street"] for b in jinfo["branches"]})
        intersections.append({
            "gml_id": f"TRAN_INTERSECTION_{j_idx:03d}",
            "name": "Skrzyżowanie: " + " / ".join(streets_here[:3]),
            "streets": streets_here,
            "degree": jinfo["deg"],
            "center": jinfo["coord"],
            "poly": jpoly,
        })

    return trimmed_segments, intersections


# ---------------------------------------------------------------------------
# Building LiDAR Analysis (from GUGiK 1m NMT + NMPT)
# ---------------------------------------------------------------------------
def analyze_building_lidar(poly, nmt, nmpt, storeys):
    e0, n0, e1, n1 = poly.bounds
    ext_pts = list(poly.exterior.coords)
    perim_g = [nmt.sample(p[0], p[1]) for p in ext_pts]
    z_ground_min = min(perim_g)

    eroded = poly.buffer(-1.5)
    sample_poly = eroded if (not eroded.is_empty and eroded.area >= 12.0) else poly

    samples = []
    for e in np.arange(e0 + 0.5, e1, 1.0):
        for n in np.arange(n0 + 0.5, n1, 1.0):
            pt = Point(e, n)
            if sample_poly.contains(pt):
                g = nmt.sample(e, n)
                s = nmpt.sample(e, n)
                samples.append((e, n, g, s, max(0.0, s - g)))

    fl = int(storeys) if str(storeys).isdigit() else 1
    area = poly.area
    height_source = "GUGiK NMPT-NMT (LiDAR 1m)"
    status = "measured"

    if samples:
        hs = np.array([x[4] for x in samples])
        gs = np.array([x[2] for x in samples])
        z_ground_med = float(np.median(gs))
        h_med = float(np.median(hs))
        h_p75 = float(np.percentile(hs, 75))
        if fl == 1 and area < 160.0 and h_med > 9.0:
            height = max(3.2, min(4.8, float(np.percentile(hs, 20))))
            if height > 6.0:
                height = 3.5
                height_source = "BDOT10k storeys (filtered canopy/overhang)"
                status = "estimated"
        else:
            height = round(max(2.6, 0.5 * h_med + 0.5 * h_p75), 2)
    else:
        z_ground_med = float(np.median(perim_g))
        height = round(fl * 3.3 + 0.8, 2)
        height_source = "BDOT10k storeys estimate"
        status = "estimated"

    z_roof = round(z_ground_med + height, 2)

    # Detect LoD2 rooftop superstructures (penthouses/mechanical cores >= 1.8m above roof)
    penthouses = []
    if len(samples) >= 40 and height >= 10.0:
        high_pts = [(e, n, s) for (e, n, g, s, h) in samples if 1.8 <= (s - z_roof) <= 12.0]
        if len(high_pts) >= 16:
            he = np.array([p[0] for p in high_pts])
            hn = np.array([p[1] for p in high_pts])
            hs_z = np.array([p[2] for p in high_pts])
            pe0, pe1 = float(np.percentile(he, 10)), float(np.percentile(he, 90))
            pn0, pn1 = float(np.percentile(hn, 10)), float(np.percentile(hn, 90))
            if (pe1 - pe0) >= 3.0 and (pn1 - pn0) >= 3.0:
                ph_box = box(pe0, pn0, pe1, pn1)
                if poly.contains(ph_box):
                    ph_z = round(float(np.percentile(hs_z, 75)), 2)
                    if ph_z - z_roof >= 1.6:
                        penthouses.append({"poly": ph_box, "z_base": z_roof, "z_top": ph_z})

    return {
        "z_ground_min": round(z_ground_min, 2),
        "z_ground_med": round(z_ground_med, 2),
        "z_roof": z_roof,
        "height": round(z_roof - z_ground_min, 2),
        "height_source": height_source,
        "height_status": status,
        "penthouses": penthouses,
        "area_m2": round(area, 1),
    }


# ---------------------------------------------------------------------------
# CityGML 3.0 XML Serialization Helpers
# ---------------------------------------------------------------------------
def fmt_poslist_3d(pts_3d):
    return " ".join(f"{x:.2f} {y:.2f} {z:.2f}" for x, y, z in pts_3d)


def make_polygon_xml(poly_id, ext_3d, holes_3d=None, indent="                "):
    ring = list(ext_3d)
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    out = [
        f'{indent}<gml:Polygon gml:id="{poly_id}" srsName="{SRS_NAME}" srsDimension="3">\n',
        f"{indent}  <gml:exterior>\n",
        f"{indent}    <gml:LinearRing>\n",
        f"{indent}      <gml:posList>{fmt_poslist_3d(ring)}</gml:posList>\n",
        f"{indent}    </gml:LinearRing>\n",
        f"{indent}  </gml:exterior>\n",
    ]
    for h in (holes_3d or []):
        hr = list(h)
        if len(hr) < 3:
            continue
        if hr[0] != hr[-1]:
            hr.append(hr[0])
        out.append(f"{indent}  <gml:interior>\n")
        out.append(f"{indent}    <gml:LinearRing>\n")
        out.append(f"{indent}      <gml:posList>{fmt_poslist_3d(hr)}</gml:posList>\n")
        out.append(f"{indent}    </gml:LinearRing>\n")
        out.append(f"{indent}  </gml:interior>\n")
    out.append(f"{indent}</gml:Polygon>\n")
    return "".join(out)


def make_shapely_poly_xml(poly_id, shapely_poly, z_fn_or_const, indent="                "):
    ext_ccw = orient_ccw_ring(shapely_poly.exterior.coords)
    if len(ext_ccw) < 3:
        return ""
    z_of = (lambda e, n: round(z_fn_or_const(e, n), 2)) if callable(z_fn_or_const) else (lambda e, n: round(z_fn_or_const, 2))
    ext_3d = [(e, n, z_of(e, n)) for e, n in ext_ccw]
    holes_3d = []
    for interior in shapely_poly.interiors:
        hc = orient_ccw_ring(interior.coords)
        if len(hc) >= 3:
            # Interior ring CW
            holes_3d.append([(e, n, z_of(e, n)) for e, n in reversed(hc)])
    return make_polygon_xml(poly_id, ext_3d, holes_3d, indent)


def make_generic_attrs_xml(attrs, indent="      "):
    out = []
    for k, v in attrs.items():
        if v is None or str(v).strip() == "":
            continue
        k_esc = xml_esc(str(k))
        if isinstance(v, bool):
            out.append(
                f"{indent}<core:genericAttribute><gen:StringAttribute>"
                f"<gen:name>{k_esc}</gen:name><gen:value>{'true' if v else 'false'}</gen:value>"
                f"</gen:StringAttribute></core:genericAttribute>\n"
            )
        elif isinstance(v, int):
            out.append(
                f"{indent}<core:genericAttribute><gen:IntAttribute>"
                f"<gen:name>{k_esc}</gen:name><gen:value>{v}</gen:value>"
                f"</gen:IntAttribute></core:genericAttribute>\n"
            )
        elif isinstance(v, float):
            out.append(
                f"{indent}<core:genericAttribute><gen:DoubleAttribute>"
                f"<gen:name>{k_esc}</gen:name><gen:value>{v:.2f}</gen:value>"
                f"</gen:DoubleAttribute></core:genericAttribute>\n"
            )
        else:
            out.append(
                f"{indent}<core:genericAttribute><gen:StringAttribute>"
                f"<gen:name>{k_esc}</gen:name><gen:value>{xml_esc(str(v))}</gen:value>"
                f"</gen:StringAttribute></core:genericAttribute>\n"
            )
    return "".join(out)


def build_building_gml(b):
    bid = b["gml_id"]
    name = xml_esc(b["name"])
    poly = b["poly"]
    ext_ccw = orient_ccw_ring(poly.exterior.coords)
    z0, z1 = b["z_ground_min"], b["z_roof"]

    ground_ring = [(e, n, z0) for e, n in reversed(ext_ccw)]
    roof_ring = [(e, n, z1) for e, n in ext_ccw]
    wall_rings = []
    m = len(ext_ccw)
    for i in range(m):
        e0, n0 = ext_ccw[i]
        e1, n1 = ext_ccw[(i + 1) % m]
        wall_rings.append([(e0, n0, z0), (e1, n1, z0), (e1, n1, z1), (e0, n0, z1)])

    lines = [
        "  <core:cityObjectMember>\n",
        f'    <bldg:Building gml:id="{bid}">\n',
        f"      <gml:name>{name}</gml:name>\n",
        f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n",
        make_generic_attrs_xml(b["attrs"], "      "),
        # GroundSurface
        "      <core:boundary>\n",
        f'        <con:GroundSurface gml:id="{bid}_ground">\n',
        "          <core:lod2MultiSurface>\n",
        f'            <gml:MultiSurface gml:id="{bid}_ground_ms" srsName="{SRS_NAME}" srsDimension="3">\n',
        "              <gml:surfaceMember>\n",
        make_polygon_xml(f"{bid}_ground_poly", ground_ring, None, "                "),
        "              </gml:surfaceMember>\n",
        "            </gml:MultiSurface>\n",
        "          </core:lod2MultiSurface>\n",
        "        </con:GroundSurface>\n",
        "      </core:boundary>\n",
        # WallSurface
        "      <core:boundary>\n",
        f'        <con:WallSurface gml:id="{bid}_walls">\n',
        "          <core:lod2MultiSurface>\n",
        f'            <gml:MultiSurface gml:id="{bid}_walls_ms" srsName="{SRS_NAME}" srsDimension="3">\n',
    ]
    for wi, wr in enumerate(wall_rings):
        lines.append("              <gml:surfaceMember>\n")
        lines.append(make_polygon_xml(f"{bid}_wall_{wi}", wr, None, "                "))
        lines.append("              </gml:surfaceMember>\n")
    lines.extend([
        "            </gml:MultiSurface>\n",
        "          </core:lod2MultiSurface>\n",
        "        </con:WallSurface>\n",
        "      </core:boundary>\n",
        # RoofSurface
        "      <core:boundary>\n",
        f'        <con:RoofSurface gml:id="{bid}_roof">\n',
        "          <core:lod2MultiSurface>\n",
        f'            <gml:MultiSurface gml:id="{bid}_roof_ms" srsName="{SRS_NAME}" srsDimension="3">\n',
        "              <gml:surfaceMember>\n",
        make_polygon_xml(f"{bid}_roof_poly", roof_ring, None, "                "),
        "              </gml:surfaceMember>\n",
        "            </gml:MultiSurface>\n",
        "          </core:lod2MultiSurface>\n",
        "        </con:RoofSurface>\n",
        "      </core:boundary>\n",
    ])
    # LoD1 & LoD2 Solids
    for lod_tag in ("lod1Solid", "lod2Solid"):
        lines.append(f"      <core:{lod_tag}>\n")
        lines.append(f'        <gml:Solid gml:id="{bid}_{lod_tag}" srsName="{SRS_NAME}" srsDimension="3">\n')
        lines.append("          <gml:exterior>\n")
        lines.append(f'            <gml:Shell gml:id="{bid}_{lod_tag}_shell">\n')
        lines.append(f'              <gml:surfaceMember xlink:href="#{bid}_ground_poly"/>\n')
        lines.append(f'              <gml:surfaceMember xlink:href="#{bid}_roof_poly"/>\n')
        for wi in range(len(wall_rings)):
            lines.append(f'              <gml:surfaceMember xlink:href="#{bid}_wall_{wi}"/>\n')
        lines.append("            </gml:Shell>\n")
        lines.append("          </gml:exterior>\n")
        lines.append("        </gml:Solid>\n")
        lines.append(f"      </core:{lod_tag}>\n")

    lines.extend([
        f"      <con:conditionOfConstruction>{b['condition']}</con:conditionOfConstruction>\n",
        "      <con:height><con:Height>\n",
        "        <con:highReference>highestRoofEdge</con:highReference>\n",
        "        <con:lowReference>lowestGroundPoint</con:lowReference>\n",
        f"        <con:status>{b['height_status']}</con:status>\n",
        f'        <con:value uom="m">{b["height"]:.2f}</con:value>\n',
        "      </con:Height></con:height>\n",
        f"      <bldg:class>{xml_esc(b['bldg_class'])}</bldg:class>\n",
        f"      <bldg:function>{xml_esc(b['function'])}</bldg:function>\n",
        f"      <bldg:usage>{xml_esc(b['usage'])}</bldg:usage>\n",
        f"      <bldg:roofType>{b['roof_code']}</bldg:roofType>\n",
        f"      <bldg:storeysAboveGround>{b['storeys']}</bldg:storeysAboveGround>\n",
    ])

    for pi, ph in enumerate(b["penthouses"]):
        pid = f"{bid}_part_{pi}"
        pccw = orient_ccw_ring(ph["poly"].exterior.coords)
        pz0, pz1 = ph["z_base"], ph["z_top"]
        pr = [(e, n, pz1) for e, n in pccw]
        pw = [
            [(pccw[i][0], pccw[i][1], pz0), (pccw[(i + 1) % len(pccw)][0], pccw[(i + 1) % len(pccw)][1], pz0),
             (pccw[(i + 1) % len(pccw)][0], pccw[(i + 1) % len(pccw)][1], pz1), (pccw[i][0], pccw[i][1], pz1)]
            for i in range(len(pccw))
        ]
        lines.extend([
            "      <bldg:buildingPart>\n",
            f'        <bldg:BuildingPart gml:id="{pid}">\n',
            f"          <gml:name>{name} - nadbudowa dachowa {pi+1}</gml:name>\n",
            "          <core:boundary><con:RoofSurface gml:id=\"" + pid + "_roof\"><core:lod2MultiSurface>\n",
            f'            <gml:MultiSurface gml:id="{pid}_roof_ms" srsName="{SRS_NAME}" srsDimension="3">\n',
            "              <gml:surfaceMember>\n",
            make_polygon_xml(f"{pid}_roof_poly", pr, None, "                "),
            "              </gml:surfaceMember>\n",
            "            </gml:MultiSurface></core:lod2MultiSurface></con:RoofSurface></core:boundary>\n",
            "          <core:boundary><con:WallSurface gml:id=\"" + pid + "_walls\"><core:lod2MultiSurface>\n",
            f'            <gml:MultiSurface gml:id="{pid}_walls_ms" srsName="{SRS_NAME}" srsDimension="3">\n',
        ])
        for pwi, pwr in enumerate(pw):
            lines.append("              <gml:surfaceMember>\n")
            lines.append(make_polygon_xml(f"{pid}_wall_{pwi}", pwr, None, "                "))
            lines.append("              </gml:surfaceMember>\n")
        lines.extend([
            "            </gml:MultiSurface></core:lod2MultiSurface></con:WallSurface></core:boundary>\n",
            "          <con:height><con:Height><con:highReference>highestRoofEdge</con:highReference>"
            "<con:lowReference>generalRoofEdge</con:lowReference><con:status>measured</con:status>"
            f'<con:value uom="m">{pz1 - pz0:.2f}</con:value></con:Height></con:height>\n',
            "        </bldg:BuildingPart>\n",
            "      </bldg:buildingPart>\n",
        ])

    lines.append("    </bldg:Building>\n")
    lines.append("  </core:cityObjectMember>\n")
    return "".join(lines)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main():
    print("1. Loading OT_ADMS_A ('Mokotów') administrative polygon & active corridor...")
    zf = zipfile.ZipFile(os.path.join(ROOT_DIR, "data", "1465_GML.zip"))
    mokotow_poly, mokotow_meta = load_mokotow_adms(zf)
    corridor_box = box(CORRIDOR_E0, CORRIDOR_N0, CORRIDOR_E1, CORRIDOR_N1)
    active_clip = mokotow_poly.intersection(corridor_box)
    e_min, n_min, e_max, n_max = active_clip.bounds
    center_e = (e_min + e_max) / 2.0
    center_n = (n_min + n_max) / 2.0
    width_m = e_max - e_min
    height_m = n_max - n_min
    print(
        f"   Mokotów OT_ADMS_A ({mokotow_meta['vertices']} vtx, {mokotow_meta['area_km2']} km^2) "
        f"-> active clipped corridor {width_m:.1f}x{height_m:.1f}m (100% within Mokotów: {corridor_box.within(mokotow_poly)})"
    )

    def to_local(e, n, z):
        return [round(e - center_e, 3), round(z - Z_REF, 3), round(-(n - center_n), 3)]

    print("2. Loading tiled 1m GUGiK NMT and NMPT mosaics...")
    nmt = RasterGrid(os.path.join(EXT_DIR, "nmt_mokotow_corridor.asc"))
    nmpt = RasterGrid(os.path.join(EXT_DIR, "nmpt_mokotow_corridor.asc"))

    print("3. Loading OSM attribute-only dictionary (with modification timestamps)...")
    osm_dict = load_osm_attribute_dictionary()
    print(
        f"   OSM attribute dictionary: {len(osm_dict['roads'])} highway ways, "
        f"{len(osm_dict['rails'])} railway ways, {len(osm_dict['buildings'])} building ways"
    )

    print("4. Extracting & ST_Intersection-clipping BDOT10k Master Geometry layers...")
    bdot_buildings = load_bdot_clipped(zf, "OT_BUBD_A", active_clip)
    bdot_ptkm = load_bdot_clipped(zf, "OT_PTKM_A", active_clip)
    bdot_ptpl = load_bdot_clipped(zf, "OT_PTPL_A", active_clip)
    bdot_roads = load_bdot_clipped(zf, "OT_SKJZ_L", active_clip)
    bdot_paths = load_bdot_clipped(zf, "OT_SKRP_L", active_clip)
    bdot_trams = load_bdot_clipped(zf, "OT_SKTR_L", active_clip)
    bdot_stops = load_bdot_clipped(zf, "OT_OIKM_P", active_clip)
    bdot_water = load_bdot_clipped(zf, "OT_PTWP_A", active_clip)
    bdot_ditches = load_bdot_clipped(zf, "OT_SWRM_L", active_clip)
    bdot_forest = load_bdot_clipped(zf, "OT_PTLZ_A", active_clip)
    bdot_grass = load_bdot_clipped(zf, "OT_PTTR_A", active_clip)
    bdot_crops = load_bdot_clipped(zf, "OT_PTUT_A", active_clip)
    bdot_trees = load_bdot_clipped(zf, "OT_OIPR_P", active_clip)
    bdot_builtup = load_bdot_clipped(zf, "OT_PTZB_A", active_clip)
    bdot_kuos = load_bdot_clipped(zf, "OT_KUOS_A", active_clip)
    bdot_kuoz = load_bdot_clipped(zf, "OT_KUOZ_A", active_clip)
    bdot_sport = load_bdot_clipped(zf, "OT_BUSP_A", active_clip)

    # -----------------------------------------------------------------------
    # A. TERRAIN (Z + 0.00 m)
    # -----------------------------------------------------------------------
    print("5. Building 3D NMT Relief (viewer 2.5m grid + CityGML TIN)...")
    v_cols, v_rows = 241, 241  # 2.5m spacing for 600x600m
    es_v = np.linspace(e_min, e_max, v_cols)
    ns_v = np.linspace(n_min, n_max, v_rows)
    elev_grid = []
    z_min_terrain, z_max_terrain = 9999.0, -9999.0
    for n in ns_v:
        row_z = []
        for e in es_v:
            z = round(nmt.sample(float(e), float(n)), 2)
            row_z.append(z)
            if z < z_min_terrain:
                z_min_terrain = z
            if z > z_max_terrain:
                z_max_terrain = z
        elev_grid.append(row_z)

    tin_cols, tin_rows = 76, 76  # 8m spacing -> 11,250 TIN triangles
    es_t = np.linspace(e_min, e_max, tin_cols)
    ns_t = np.linspace(n_min, n_max, tin_rows)
    tin_z = [[round(nmt.sample(float(e), float(n)), 2) for e in es_t] for n in ns_t]

    # -----------------------------------------------------------------------
    # B. TRANSPORT AREAS & PLAZAS: OT_PTKM_A + OT_PTPL_A (Z + 0.03 m)
    # -----------------------------------------------------------------------
    print("6. Processing BDOT10k OT_PTKM_A (with interior holes) & OT_PTPL_A at Z + 0.03 m...")
    ptkm_polys = []
    squares = []
    for idx, f_ptkm in enumerate(bdot_ptkm, start=1):
        for si, poly in enumerate(iter_polygons(f_ptkm["geom"])):
            ptkm_polys.append(poly)
            squares.append({
                "gml_id": f"TRAN_PTKM_{idx:02d}_{si}",
                "name": f"Teren pod drogami i komunikacją (BDOT10k OT_PTKM_A #{idx})",
                "kind": "transport_corridor",
                "source": "BDOT10k OT_PTKM_A (Master Geometry)",
                "bdot_version": f_ptkm["props"].get("wersja", ""),
                "material": "nawierzchnia komunikacyjna",
                "poly": poly,
                "holes_count": len(poly.interiors),
            })
    ptkm_union = unary_union(ptkm_polys) if ptkm_polys else None

    for idx, f_pl in enumerate(bdot_ptpl, start=1):
        for si, poly in enumerate(iter_polygons(f_pl["geom"])):
            squares.append({
                "gml_id": f"TRAN_PTPL_{idx:02d}_{si}",
                "name": f"Plac utwardzony (BDOT10k OT_PTPL_A #{idx})",
                "kind": "plaza",
                "source": "BDOT10k OT_PTPL_A (Master Geometry)",
                "bdot_version": f_pl["props"].get("wersja", ""),
                "material": f_pl["props"].get("materialNawierzchni", "masa bitumiczna"),
                "poly": poly,
                "holes_count": len(poly.interiors),
            })
    print(f"   OT_PTKM_A + OT_PTPL_A polygons: {len(squares)} (preserving all interior islands/holes)")

    # -----------------------------------------------------------------------
    # C. ROADS (OT_SKJZ_L ONLY) + OSM ATTRIBUTE DICTIONARY + INTERSECTION TRIMMING (Z + 0.06 m)
    # -----------------------------------------------------------------------
    print("7. Building BDOT10k OT_SKJZ_L Roads + OSM Timestamp Attribute Merge + Intersection Trimming (Z + 0.06 m)...")

    def fallback_width_from_class(klasa, lanes_str):
        if lanes_str and str(lanes_str).isdigit():
            return max(4.5, int(lanes_str) * 3.1)
        k = klasa.lower()
        if "przyśpieszonego" in k or "przyspieszonego" in k:
            return 9.5
        if "główna" in k:
            return 8.5
        if "zbiorcza" in k:
            return 7.0
        if "lokalna" in k:
            return 5.5
        return 4.2

    raw_road_segs = []
    osm_merged_count = 0
    osm_newer_count = 0
    for rf in bdot_roads:
        p = rf["props"]
        klasa = p.get("klasaDrogi", "droga wewnętrzna")
        for line in iter_lines(rf["geom"]):
            enr = enrich_bdot_road_from_osm(line, p, osm_dict)
            if enr["osm_applied_attrs"]:
                osm_merged_count += 1
            if enr["osm_newer_than_bdot"]:
                osm_newer_count += 1
            width_m = enr["width_bdot"] if enr["width_bdot"] else fallback_width_from_class(klasa, enr["lanes"])
            # Clamp realistic carriageway width
            width_m = max(3.0, min(16.0, width_m))
            raw_road_segs.append({
                "line": line,
                "half_w": width_m / 2.0,
                "width_m": round(width_m, 2),
                "street": enr["street"],
                "klasa": klasa,
                "material": enr["material"],
                "lanes": enr["lanes"],
                "lanes_forward": enr["lanes_forward"],
                "lanes_backward": enr["lanes_backward"],
                "bus_lanes": enr["bus_lanes"],
                "oneway": enr["oneway"],
                "maxspeed": enr["maxspeed"],
                "turn_lanes": enr["turn_lanes"],
                "bdot_id": p.get("lokalnyId", rf["id"]),
                "bdot_version": enr["bdot_version"],
                "osm_way_id": enr["osm_way_id"],
                "osm_timestamp": enr["osm_timestamp"],
                "osm_newer_than_bdot": enr["osm_newer_than_bdot"],
                "osm_applied_attrs": ", ".join(enr["osm_applied_attrs"]),
                "bdot_kept_attrs": ", ".join(enr["bdot_kept_attrs"]),
            })

    trimmed_roads, intersections = build_trimmed_road_network(raw_road_segs, ptkm_union)
    roads_grouped = collections.defaultdict(list)
    for seg in trimmed_roads:
        roads_grouped[seg["street"]].append(seg)
    print(
        f"   BDOT10k OT_SKJZ_L: {len(raw_road_segs)} raw -> {len(trimmed_roads)} trimmed ribbons, "
        f"{len(intersections)} tran:Intersection hubs | OSM attr-enriched: {osm_merged_count} "
        f"(OSM newer than BDOT10k: {osm_newer_count})"
    )

    # -----------------------------------------------------------------------
    # D. FOOTPATHS & CYCLEWAYS: BDOT10k OT_SKRP_L ONLY (Z + 0.045 m)
    # -----------------------------------------------------------------------
    print("8. Building BDOT10k OT_SKRP_L Footpaths & Cycleways (Z + 0.045 m)...")
    aux_paths = []
    for idx, pf in enumerate(bdot_paths, start=1):
        p = pf["props"]
        rodzaj = p.get("rodzaj", "ciąg pieszy")
        mat = p.get("materialNawierzchni", "kostka prefabrykowana")
        is_cycle = "rower" in rodzaj.lower()
        hw = 1.15 if is_cycle else 0.95
        for ci, line in enumerate(iter_lines(pf["geom"])):
            poly, _, _ = polyline_to_ribbon_polygon(line, hw, densify_step=8.0)
            if poly is None or poly.is_empty:
                continue
            aux_paths.append({
                "gml_id": f"TRAN_AUX_{idx:03d}_{ci}",
                "kind": "cycleway" if is_cycle else "footway",
                "rodzaj": rodzaj,
                "material": mat,
                "poly": poly,
            })

    # -----------------------------------------------------------------------
    # E. TRAMWAY: BDOT10k OT_SKTR_L ONLY (Z + 0.09 m, rails Z + 0.12 m)
    # -----------------------------------------------------------------------
    print("9. Building BDOT10k OT_SKTR_L Tramway (Z + 0.09 m)...")
    tram_sections = []
    for idx, tf in enumerate(bdot_trams, start=1):
        p = tf["props"]
        tracks = int(p.get("liczbaTorow", 2)) if str(p.get("liczbaTorow", "")).isdigit() else 2
        hw = 3.2 if tracks >= 2 else 1.7
        for ci, line in enumerate(iter_lines(tf["geom"])):
            poly, _, _ = polyline_to_ribbon_polygon(line, hw, densify_step=6.0)
            if poly is None or poly.is_empty:
                continue
            # Build steel rail lines strictly from BDOT10k centerline
            line_d = shapely.segmentize(line, max_segment_length=6.0)
            if tracks >= 2:
                _, r1l, r1r = polyline_to_ribbon_polygon(line_d, 1.8, 6.0)
                _, r2l, r2r = polyline_to_ribbon_polygon(line_d, 0.4, 6.0)
                rails = [r1l, r2l, r2r, r1r]
            else:
                _, r1l, r1r = polyline_to_ribbon_polygon(line_d, 0.72, 6.0)
                rails = [r1l, r1r]
            tram_sections.append({
                "gml_id": f"TRAN_TRAM_{idx:02d}_{ci}",
                "name": "Torowisko tramwajowe — BDOT10k OT_SKTR_L (ul. Jana III Sobieskiego)",
                "tracks": tracks,
                "electrified": p.get("rodzajTrakcji", "zelektryfikowana"),
                "bdot_version": p.get("wersja", ""),
                "poly": poly,
                "rails": rails,
            })
    print(f"   BDOT10k OT_SKTR_L tram sections: {len(tram_sections)}")

    # -----------------------------------------------------------------------
    # F. BUILDINGS: BDOT10k OT_BUBD_A ONLY + GUGiK NMPT Heights + OSM Attr Dictionary
    # -----------------------------------------------------------------------
    print("10. Building BDOT10k OT_BUBD_A Buildings (Master Geometry + LiDAR NMPT + OSM Attributes)...")

    def classify_bldg(fn):
        s = fn.lower()
        if "szpital" in s or "zdrow" in s:
            return "hospital", "1060"
        if "hotel" in s:
            return "hotel", "1050"
        if "biur" in s or "firm" in s:
            return "office", "1030"
        if "mieszkal" in s or "wielorodzin" in s or "jednorodzin" in s:
            return "residential", "1000"
        if "handlow" in s or "usług" in s:
            return "commercial", "1020"
        if "oświat" in s or "szko" in s or "przedszkol" in s:
            return "education", "1070"
        if "stacja" in s or "transformator" in s or "technicz" in s:
            return "utility", "1090"
        if "gara" in s:
            return "garage", "1080"
        return "outbuilding", "1100"

    buildings = []
    b_counter = 0
    for bf in bdot_buildings:
        p = bf["props"]
        for poly in iter_polygons(bf["geom"]):
            if poly.area < 8.0:
                continue
            b_counter += 1
            enr = enrich_bdot_bldg_from_osm(poly, p, osm_dict)
            storeys = int(p.get("liczbaKondygnacji", 1)) if str(p.get("liczbaKondygnacji", "")).isdigit() else 1
            fn = p.get("przewazajacaFunkcjaBudynku") or p.get("funkcjaOgolnaBudynku") or "budynek"
            extra = p.get("informacjaDodatkowa", "")

            if enr["osm_name"]:
                display_name = enr["osm_name"]
            elif extra:
                display_name = f"{extra} ({fn})"
            elif enr["address"]:
                display_name = f"{fn.capitalize()} — ul. {enr['address']}"
            else:
                display_name = f"{fn.capitalize()} #{b_counter}"

            lidar = analyze_building_lidar(poly, nmt, nmpt, storeys)
            cat, bldg_class = classify_bldg(fn)
            roof_shape = enr["roof_shape"]
            roof_code = "1030" if roof_shape in ("gabled", "hipped", "pyramidal") else "1000"

            buildings.append({
                "gml_id": f"BLDG_BDOT_{b_counter:03d}",
                "name": display_name,
                "category": cat,
                "bldg_class": bldg_class,
                "function": fn,
                "usage": p.get("funkcjaSzczegolowaBudynku", fn),
                "storeys": storeys,
                "condition": enr["condition"],
                "poly": poly,
                "z_ground_min": lidar["z_ground_min"],
                "z_roof": lidar["z_roof"],
                "height": lidar["height"],
                "height_status": lidar["height_status"],
                "roof_shape": roof_shape,
                "roof_code": roof_code,
                "penthouses": lidar["penthouses"],
                "attrs": {
                    "geometry_master": "BDOT10k OT_BUBD_A",
                    "bdot10k_id": p.get("lokalnyId", bf["id"]),
                    "bdot_version": p.get("wersja", ""),
                    "egib_id": p.get("identyfikatorEGiB", ""),
                    "funkcja_bdot": fn,
                    "informacja_dodatkowa": extra,
                    "osm_attr_id": enr["osm_id"],
                    "osm_timestamp": enr["osm_timestamp"],
                    "osm_applied_attrs": ", ".join(enr["osm_applied_attrs"]),
                    "address": enr["address"],
                    "height_source": lidar["height_source"],
                    "ground_elevation_m": lidar["z_ground_min"],
                    "roof_elevation_m": lidar["z_roof"],
                    "footprint_area_m2": lidar["area_m2"],
                },
            })
    print(f"   BDOT10k OT_BUBD_A buildings: {len(buildings)} (0 OSM geometries)")

    # -----------------------------------------------------------------------
    # G. WATER, VEGETATION, LANDUSE, FURNITURE
    # -----------------------------------------------------------------------
    print("11. Processing WaterBody, Vegetation, LandUse, CityFurniture...")
    waterbodies = []
    for idx, wf in enumerate(bdot_water, start=1):
        for si, poly in enumerate(iter_polygons(wf["geom"])):
            zs = [nmt.sample(e, n) for e, n in poly.exterior.coords]
            z_w = round(float(np.percentile(zs, 20)) + 0.15, 2)
            waterbodies.append({
                "gml_id": f"WTR_BDOT_{idx:02d}_{si}",
                "name": wf["props"].get("nazwa", "Bernardyńska Woda"),
                "kind": wf["props"].get("rodzaj", "woda stojąca"),
                "poly": poly,
                "z_water": z_w,
            })
    for idx, df in enumerate(bdot_ditches, start=1):
        for ci, line in enumerate(iter_lines(df["geom"])):
            poly, _, _ = polyline_to_ribbon_polygon(line, 1.3, 8.0)
            if poly is not None and not poly.is_empty:
                zs = [nmt.sample(e, n) for e, n in poly.exterior.coords]
                waterbodies.append({
                    "gml_id": f"WTR_DITCH_{idx:02d}_{ci}",
                    "name": f"Rów melioracyjny #{idx}",
                    "kind": "rów melioracyjny",
                    "poly": poly,
                    "z_water": round(float(np.mean(zs)) + 0.08, 2),
                })

    plant_covers = []
    for label, feats, avg_h in [("forest", bdot_forest, 14.0), ("grass", bdot_grass, 0.3), ("allotment", bdot_crops, 1.8)]:
        for idx, vf in enumerate(feats, start=1):
            for si, poly in enumerate(iter_polygons(vf["geom"])):
                if poly.area >= 15.0:
                    plant_covers.append({
                        "gml_id": f"VEG_PC_{label.upper()}_{idx:02d}_{si}",
                        "name": vf["props"].get("rodzaj", label),
                        "kind": label,
                        "avg_height": avg_h,
                        "poly": poly,
                    })

    land_uses = []
    for kind, feats, def_nm in [
        ("built_up", bdot_builtup, "Teren zabudowany"),
        ("hospital_complex", bdot_kuoz, "Zespół opieki zdrowotnej"),
        ("education_complex", bdot_kuos, "Zespół oświaty"),
        ("playground", bdot_sport, "Plac gier i zabaw"),
    ]:
        for idx, lf in enumerate(feats, start=1):
            for si, poly in enumerate(iter_polygons(lf["geom"])):
                if poly.area >= 15.0:
                    p = lf["props"]
                    land_uses.append({
                        "gml_id": f"LUSE_{kind.upper()}_{idx:02d}_{si}",
                        "name": p.get("nazwa") or p.get("rodzaj") or def_nm,
                        "kind": kind,
                        "function": p.get("rodzaj", kind),
                        "poly": poly,
                    })

    # Trees: BDOT10k OT_OIPR_P + OSM point trees clipped to active_clip (outside buildings)
    bldg_union = unary_union([b["poly"] for b in buildings]) if buildings else None
    trees = []

    def try_add_tree(pt, src, tags):
        if not active_clip.contains(pt):
            return
        if bldg_union is not None and bldg_union.contains(pt):
            return
        e, n = pt.x, pt.y
        for t in trees:
            if math.hypot(e - t["e"], n - t["n"]) < 3.5:
                return
        zg = round(nmt.sample(e, n), 2)
        h_lidar = max(
            max(0.0, nmpt.sample(e + de, n + dn) - nmt.sample(e + de, n + dn))
            for de in (-1.5, 0.0, 1.5)
            for dn in (-1.5, 0.0, 1.5)
        )
        if 2.5 <= h_lidar <= 26.0:
            h, h_src = round(h_lidar, 2), "GUGiK NMPT-NMT"
        else:
            h, h_src = round(7.5 + (len(trees) % 5) * 1.4, 2), "estimated"
        trees.append({
            "gml_id": f"VEG_TREE_{len(trees)+1:03d}",
            "name": f"Drzewo #{len(trees)+1}",
            "e": round(e, 2), "n": round(n, 2), "z": zg,
            "height": h,
            "crown_diameter": round(max(2.6, min(9.5, h * 0.45)), 2),
            "trunk_diameter": round(max(0.22, min(0.75, h * 0.035)), 2),
            "species": tags.get("species:pl") or tags.get("species") or tags.get("leaf_type", "deciduous"),
            "source": src,
            "height_source": h_src,
        })

    for bt in bdot_trees:
        if isinstance(bt["geom"], Point):
            try_add_tree(bt["geom"], "BDOT10k OT_OIPR_P + GUGiK NMPT", bt["props"])
    for ot in osm_dict["trees"]:
        try_add_tree(ot["geom"], "OSM point + GUGiK NMPT", ot["tags"])

    # CityFurniture: BDOT10k OT_OIKM_P transit stops + OSM point lamps/catenary masts inside active_clip
    furniture = []
    for idx, st in enumerate(bdot_stops, start=1):
        if not isinstance(st["geom"], Point):
            continue
        e, n = st["geom"].x, st["geom"].y
        p = st["props"]
        furniture.append({
            "gml_id": f"FRN_STOP_{idx:02d}",
            "name": p.get("nazwa", f"Przystanek #{idx}"),
            "kind": "transit_stop",
            "function": p.get("rodzaj", "przystanek autobusowy lub tramwajowy"),
            "e": round(e, 2), "n": round(n, 2), "z": round(nmt.sample(e, n), 2),
            "source": "BDOT10k OT_OIKM_P",
        })
    for idx, fr in enumerate(osm_dict["furniture"], start=1):
        if not active_clip.contains(fr["geom"]):
            continue
        e, n = fr["geom"].x, fr["geom"].y
        kind_pl = {"street_lamp": "Latarnia uliczna", "catenary_mast": "Słup trakcji tramwajowej"}.get(fr["kind"], fr["kind"])
        furniture.append({
            "gml_id": f"FRN_PT_{idx:03d}",
            "name": f"{kind_pl} #{idx}",
            "kind": fr["kind"],
            "function": kind_pl,
            "e": round(e, 2), "n": round(n, 2), "z": round(nmt.sample(e, n), 2),
            "source": "OSM point furniture",
        })

    # -----------------------------------------------------------------------
    # WRITE OGC CITYGML 3.0 GML FILE
    # -----------------------------------------------------------------------
    gml_path = os.path.join(OUT_DIR, "warszawa_mokotow_citygml3.gml")
    print(f"12. Writing OGC CityGML 3.0 document -> {gml_path} ...")
    z_max_all = max([z_max_terrain] + [b["z_roof"] for b in buildings])

    with open(gml_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(
            '<core:CityModel gml:id="Warszawa_Mokotow_ADMS_CityGML3"\n'
            '  xmlns:core="http://www.opengis.net/citygml/3.0"\n'
            '  xmlns:bldg="http://www.opengis.net/citygml/building/3.0"\n'
            '  xmlns:con="http://www.opengis.net/citygml/construction/3.0"\n'
            '  xmlns:tran="http://www.opengis.net/citygml/transportation/3.0"\n'
            '  xmlns:dem="http://www.opengis.net/citygml/relief/3.0"\n'
            '  xmlns:veg="http://www.opengis.net/citygml/vegetation/3.0"\n'
            '  xmlns:wtr="http://www.opengis.net/citygml/waterbody/3.0"\n'
            '  xmlns:luse="http://www.opengis.net/citygml/landuse/3.0"\n'
            '  xmlns:frn="http://www.opengis.net/citygml/cityfurniture/3.0"\n'
            '  xmlns:gen="http://www.opengis.net/citygml/generics/3.0"\n'
            '  xmlns:gml="http://www.opengis.net/gml/3.2"\n'
            '  xmlns:xlink="http://www.w3.org/1999/xlink"\n'
            '  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
            '  xsi:schemaLocation="\n'
            '    http://www.opengis.net/citygml/3.0 https://schemas.opengis.net/citygml/3.0/core.xsd\n'
            '    http://www.opengis.net/citygml/building/3.0 https://schemas.opengis.net/citygml/building/3.0/building.xsd\n'
            '    http://www.opengis.net/citygml/construction/3.0 https://schemas.opengis.net/citygml/construction/3.0/construction.xsd\n'
            '    http://www.opengis.net/citygml/transportation/3.0 https://schemas.opengis.net/citygml/transportation/3.0/transportation.xsd\n'
            '    http://www.opengis.net/citygml/relief/3.0 https://schemas.opengis.net/citygml/relief/3.0/relief.xsd\n'
            '    http://www.opengis.net/citygml/vegetation/3.0 https://schemas.opengis.net/citygml/vegetation/3.0/vegetation.xsd\n'
            '    http://www.opengis.net/citygml/waterbody/3.0 https://schemas.opengis.net/citygml/waterbody/3.0/waterBody.xsd\n'
            '    http://www.opengis.net/citygml/landuse/3.0 https://schemas.opengis.net/citygml/landuse/3.0/landUse.xsd\n'
            '    http://www.opengis.net/citygml/cityfurniture/3.0 https://schemas.opengis.net/citygml/cityfurniture/3.0/cityFurniture.xsd\n'
            '    http://www.opengis.net/citygml/generics/3.0 https://schemas.opengis.net/citygml/generics/3.0/generics.xsd">\n'
        )
        f.write(
            "  <gml:description>Model 3D OGC CityGML 3.0 dzielnicy Mokotow (korytarz ul. Sobieskiego / al. Witosa / ul. Idzikowskiego) "
            "przycinaly do poligonu OT_ADMS_A Mokotowa. Geometria referencyjna: wylacznie BDOT10k (OT_BUBD_A, OT_SKJZ_L, OT_SKTR_L, OT_PTKM_A). "
            "Dane OSM uzyte wylacznie jako slownik atrybutow z weryfikacja znacznikow czasu.</gml:description>\n"
        )
        f.write("  <gml:name>Warszawa Mokotow (OT_ADMS_A) - CityGML 3.0</gml:name>\n")
        f.write("  <gml:boundedBy>\n")
        f.write(f'    <gml:Envelope srsName="{SRS_NAME}" srsDimension="3">\n')
        f.write(f"      <gml:lowerCorner>{e_min:.2f} {n_min:.2f} {z_min_terrain:.2f}</gml:lowerCorner>\n")
        f.write(f"      <gml:upperCorner>{e_max:.2f} {n_max:.2f} {z_max_all:.2f}</gml:upperCorner>\n")
        f.write("    </gml:Envelope>\n")
        f.write("  </gml:boundedBy>\n")
        f.write(f"  <core:creationDate>{CREATION_DATE}</core:creationDate>\n")

        # 1. ReliefFeature (Z + 0.00 m)
        f.write("  <core:cityObjectMember>\n")
        f.write('    <dem:ReliefFeature gml:id="RELIEF_NMT_MOKOTOW">\n')
        f.write("      <gml:name>Numeryczny Model Terenu (GUGiK NMT 1m kafelkowany, PL-EVRF2007-NH)</gml:name>\n")
        f.write(f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
        f.write(make_generic_attrs_xml({
            "source": "GUGiK WCS DTM_PL-EVRF2007-NH (2x2 tiles, 1m)",
            "z_offset_m": Z_OFF_TERRAIN,
            "adms_unit": "Mokotów (OT_ADMS_A)",
            "min_elevation_m": z_min_terrain,
            "max_elevation_m": z_max_terrain,
        }, "      "))
        f.write("      <dem:lod>1</dem:lod>\n")
        f.write("      <dem:reliefComponent><dem:TINRelief gml:id=\"TIN_NMT_MOKOTOW\"><dem:lod>1</dem:lod><dem:tin>\n")
        f.write(f'        <gml:TriangulatedSurface gml:id="TIN_SURF_001" srsName="{SRS_NAME}" srsDimension="3"><gml:patches>\n')
        tri_count = 0
        for r in range(tin_rows - 1):
            for c in range(tin_cols - 1):
                p00 = (es_t[c], ns_t[r], tin_z[r][c])
                p10 = (es_t[c + 1], ns_t[r], tin_z[r][c + 1])
                p11 = (es_t[c + 1], ns_t[r + 1], tin_z[r + 1][c + 1])
                p01 = (es_t[c], ns_t[r + 1], tin_z[r + 1][c])
                for tri in ((p00, p10, p11, p00), (p00, p11, p01, p00)):
                    tri_count += 1
                    f.write(
                        "          <gml:Triangle><gml:exterior><gml:LinearRing>"
                        f"<gml:posList>{fmt_poslist_3d(tri)}</gml:posList>"
                        "</gml:LinearRing></gml:exterior></gml:Triangle>\n"
                    )
        f.write("        </gml:patches></gml:TriangulatedSurface>\n")
        f.write("      </dem:tin></dem:TINRelief></dem:reliefComponent>\n")
        f.write("    </dem:ReliefFeature>\n")
        f.write("  </core:cityObjectMember>\n")

        # 2. Buildings (BDOT10k OT_BUBD_A Master Geometry)
        for b in buildings:
            f.write(build_building_gml(b))

        # 3. Roads (BDOT10k OT_SKJZ_L Master Geometry, Z + 0.06 m) with Sections + Intersections
        road_idx = 0
        for street, secs in roads_grouped.items():
            road_idx += 1
            rid = f"TRAN_ROAD_{road_idx:03d}"
            f.write("  <core:cityObjectMember>\n")
            f.write(f'    <tran:Road gml:id="{rid}">\n')
            f.write(f"      <gml:name>{xml_esc(street)}</gml:name>\n")
            f.write(f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            f.write(make_generic_attrs_xml({
                "geometry_master": "BDOT10k OT_SKJZ_L",
                "z_offset_m": Z_OFF_ROAD,
                "bdot_version": secs[0]["bdot_version"],
                "road_class": secs[0]["klasa"],
                "surface_material": secs[0]["material"],
                "lanes": secs[0]["lanes"],
                "bus_lanes": secs[0]["bus_lanes"],
                "oneway": secs[0]["oneway"],
                "maxspeed": secs[0]["maxspeed"],
                "osm_timestamp": secs[0]["osm_timestamp"],
                "osm_applied_attrs": secs[0]["osm_applied_attrs"],
            }, "      "))
            f.write(f"      <tran:class>{xml_esc(secs[0]['klasa'])}</tran:class>\n")
            f.write("      <tran:function>road</tran:function>\n")
            for s_idx, sec in enumerate(secs, start=1):
                sid = f"{rid}_SEC_{s_idx:02d}"
                f.write("      <tran:section>\n")
                f.write(f'        <tran:Section gml:id="{sid}">\n')
                f.write("          <tran:trafficSpace>\n")
                f.write(f'            <tran:TrafficSpace gml:id="{sid}_TS">\n')
                f.write("              <core:boundary>\n")
                f.write(f'                <tran:TrafficArea gml:id="{sid}_TA">\n')
                f.write("                  <core:lod2MultiSurface>\n")
                f.write(f'                    <gml:MultiSurface gml:id="{sid}_MS" srsName="{SRS_NAME}" srsDimension="3">\n')
                for pi, rp in enumerate(iter_polygons(sec["ribbon_poly"])):
                    pxml = make_shapely_poly_xml(f"{sid}_P{pi}", rp, lambda e, n: nmt.sample(e, n) + Z_OFF_ROAD, "                        ")
                    if pxml:
                        f.write("                      <gml:surfaceMember>\n" + pxml + "                      </gml:surfaceMember>\n")
                f.write("                    </gml:MultiSurface>\n")
                f.write("                  </core:lod2MultiSurface>\n")
                f.write("                  <tran:function>drivingLane</tran:function>\n")
                f.write(f"                  <tran:surfaceMaterial>{xml_esc(sec['material'])}</tran:surfaceMaterial>\n")
                f.write("                </tran:TrafficArea>\n")
                f.write("              </core:boundary>\n")
                f.write("              <tran:function>drivingLane</tran:function>\n")
                f.write("              <tran:granularity>way</tran:granularity>\n")
                direction = "forwards" if sec["oneway"] == "yes" else "both"
                f.write(f"              <tran:trafficDirection>{direction}</tran:trafficDirection>\n")
                f.write("            </tran:TrafficSpace>\n")
                f.write("          </tran:trafficSpace>\n")
                f.write("        </tran:Section>\n")
                f.write("      </tran:section>\n")
            # Attach Intersections to the primary road network hub (first road or dedicated Road)
            if road_idx == 1:
                for isec in intersections:
                    iid = isec["gml_id"]
                    f.write("      <tran:intersection>\n")
                    f.write(f'        <tran:Intersection gml:id="{iid}">\n')
                    f.write(f"          <gml:name>{xml_esc(isec['name'])}</gml:name>\n")
                    f.write("          <tran:trafficSpace>\n")
                    f.write(f'            <tran:TrafficSpace gml:id="{iid}_TS">\n')
                    f.write("              <core:boundary>\n")
                    f.write(f'                <tran:TrafficArea gml:id="{iid}_TA">\n')
                    f.write("                  <core:lod2MultiSurface>\n")
                    f.write(f'                    <gml:MultiSurface gml:id="{iid}_MS" srsName="{SRS_NAME}" srsDimension="3">\n')
                    for pi, jp in enumerate(iter_polygons(isec["poly"])):
                        pxml = make_shapely_poly_xml(f"{iid}_P{pi}", jp, lambda e, n: nmt.sample(e, n) + Z_OFF_ROAD, "                        ")
                        if pxml:
                            f.write("                      <gml:surfaceMember>\n" + pxml + "                      </gml:surfaceMember>\n")
                    f.write("                    </gml:MultiSurface>\n")
                    f.write("                  </core:lod2MultiSurface>\n")
                    f.write("                  <tran:function>roadIntersection</tran:function>\n")
                    f.write("                  <tran:surfaceMaterial>masa bitumiczna</tran:surfaceMaterial>\n")
                    f.write("                </tran:TrafficArea>\n")
                    f.write("              </core:boundary>\n")
                    f.write("              <tran:function>roadIntersection</tran:function>\n")
                    f.write("              <tran:granularity>way</tran:granularity>\n")
                    f.write("            </tran:TrafficSpace>\n")
                    f.write("          </tran:trafficSpace>\n")
                    f.write("          <tran:class>intersection</tran:class>\n")
                    f.write("        </tran:Intersection>\n")
                    f.write("      </tran:intersection>\n")
            f.write("    </tran:Road>\n")
            f.write("  </core:cityObjectMember>\n")

        # 3b. Footpaths / Cycleways (BDOT10k OT_SKRP_L, Z + 0.045 m)
        if aux_paths:
            f.write("  <core:cityObjectMember>\n")
            f.write('    <tran:Road gml:id="TRAN_PEDESTRIAN_CYCLE_BDOT">\n')
            f.write("      <gml:name>Sieć ciągów pieszych i rowerowych (BDOT10k OT_SKRP_L)</gml:name>\n")
            f.write(f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            for ap in aux_paths:
                aid = ap["gml_id"]
                f.write("      <tran:auxiliaryTrafficSpace>\n")
                f.write(f'        <tran:AuxiliaryTrafficSpace gml:id="{aid}_ATS">\n')
                f.write("          <core:boundary>\n")
                f.write(f'            <tran:AuxiliaryTrafficArea gml:id="{aid}_ATA">\n')
                f.write("              <core:lod2MultiSurface>\n")
                f.write(f'                <gml:MultiSurface gml:id="{aid}_MS" srsName="{SRS_NAME}" srsDimension="3">\n')
                for pi, pp in enumerate(iter_polygons(ap["poly"])):
                    pxml = make_shapely_poly_xml(f"{aid}_P{pi}", pp, lambda e, n: nmt.sample(e, n) + Z_OFF_FOOTPATH, "                    ")
                    if pxml:
                        f.write("                  <gml:surfaceMember>\n" + pxml + "                  </gml:surfaceMember>\n")
                f.write("                </gml:MultiSurface>\n")
                f.write("              </core:lod2MultiSurface>\n")
                f.write(f"              <tran:function>{ap['kind']}</tran:function>\n")
                f.write(f"              <tran:surfaceMaterial>{xml_esc(ap['material'])}</tran:surfaceMaterial>\n")
                f.write("            </tran:AuxiliaryTrafficArea>\n")
                f.write("          </core:boundary>\n")
                f.write(f"          <tran:function>{ap['kind']}</tran:function>\n")
                f.write("          <tran:granularity>way</tran:granularity>\n")
                f.write("        </tran:AuxiliaryTrafficSpace>\n")
                f.write("      </tran:auxiliaryTrafficSpace>\n")
            f.write("      <tran:class>pedestrianAndCycleNetwork</tran:class>\n")
            f.write("    </tran:Road>\n")
            f.write("  </core:cityObjectMember>\n")

        # 4. Tramway (BDOT10k OT_SKTR_L ONLY, Z + 0.09 m)
        if tram_sections:
            f.write("  <core:cityObjectMember>\n")
            f.write('    <tran:Railway gml:id="TRAN_RAILWAY_SOBIESKIEGO_BDOT">\n')
            f.write("      <gml:name>Linia tramwajowa — BDOT10k OT_SKTR_L (ul. Jana III Sobieskiego)</gml:name>\n")
            f.write(f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            f.write(make_generic_attrs_xml({
                "geometry_master": "BDOT10k OT_SKTR_L",
                "z_offset_m": Z_OFF_TRAM,
                "bdot_version": tram_sections[0]["bdot_version"],
                "tracks": tram_sections[0]["tracks"],
                "traction": tram_sections[0]["electrified"],
            }, "      "))
            for ts in tram_sections:
                tid = ts["gml_id"]
                f.write("      <tran:trafficSpace>\n")
                f.write(f'        <tran:TrafficSpace gml:id="{tid}_TS">\n')
                f.write("          <core:boundary>\n")
                f.write(f'            <tran:TrafficArea gml:id="{tid}_TA">\n')
                f.write("              <core:lod2MultiSurface>\n")
                f.write(f'                <gml:MultiSurface gml:id="{tid}_MS" srsName="{SRS_NAME}" srsDimension="3">\n')
                for pi, tp in enumerate(iter_polygons(ts["poly"])):
                    pxml = make_shapely_poly_xml(f"{tid}_P{pi}", tp, lambda e, n: nmt.sample(e, n) + Z_OFF_TRAM, "                    ")
                    if pxml:
                        f.write("                  <gml:surfaceMember>\n" + pxml + "                  </gml:surfaceMember>\n")
                f.write("                </gml:MultiSurface>\n")
                f.write("              </core:lod2MultiSurface>\n")
                f.write("              <tran:function>tramTrack</tran:function>\n")
                f.write("              <tran:surfaceMaterial>greenTrackbed</tran:surfaceMaterial>\n")
                f.write("            </tran:TrafficArea>\n")
                f.write("          </core:boundary>\n")
                f.write("          <tran:function>tramTrack</tran:function>\n")
                f.write("          <tran:granularity>way</tran:granularity>\n")
                f.write("          <tran:trafficDirection>both</tran:trafficDirection>\n")
                f.write("        </tran:TrafficSpace>\n")
                f.write("      </tran:trafficSpace>\n")
            f.write("      <tran:class>tramway</tran:class>\n")
            f.write("      <tran:function>urbanRail</tran:function>\n")
            f.write("    </tran:Railway>\n")
            f.write("  </core:cityObjectMember>\n")

        # 5. Transport Areas & Plazas (BDOT10k OT_PTKM_A & OT_PTPL_A, Z + 0.03 m)
        for sq in squares:
            sid = sq["gml_id"]
            f.write("  <core:cityObjectMember>\n")
            f.write(f'    <tran:Square gml:id="{sid}">\n')
            f.write(f"      <gml:name>{xml_esc(sq['name'])}</gml:name>\n")
            f.write(f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            f.write(make_generic_attrs_xml({
                "geometry_master": sq["source"],
                "z_offset_m": Z_OFF_PTKM,
                "bdot_version": sq["bdot_version"],
                "interior_holes": sq["holes_count"],
            }, "      "))
            f.write("      <tran:auxiliaryTrafficSpace>\n")
            f.write(f'        <tran:AuxiliaryTrafficSpace gml:id="{sid}_ATS">\n')
            f.write("          <core:boundary>\n")
            f.write(f'            <tran:AuxiliaryTrafficArea gml:id="{sid}_ATA">\n')
            f.write("              <core:lod2MultiSurface>\n")
            f.write(f'                <gml:MultiSurface gml:id="{sid}_MS" srsName="{SRS_NAME}" srsDimension="3">\n')
            pxml = make_shapely_poly_xml(f"{sid}_POLY", sq["poly"], lambda e, n: nmt.sample(e, n) + Z_OFF_PTKM, "                    ")
            if pxml:
                f.write("                  <gml:surfaceMember>\n" + pxml + "                  </gml:surfaceMember>\n")
            f.write("                </gml:MultiSurface>\n")
            f.write("              </core:lod2MultiSurface>\n")
            f.write(f"              <tran:function>{sq['kind']}</tran:function>\n")
            f.write(f"              <tran:surfaceMaterial>{xml_esc(sq['material'])}</tran:surfaceMaterial>\n")
            f.write("            </tran:AuxiliaryTrafficArea>\n")
            f.write("          </core:boundary>\n")
            f.write(f"          <tran:function>{sq['kind']}</tran:function>\n")
            f.write("        </tran:AuxiliaryTrafficSpace>\n")
            f.write("      </tran:auxiliaryTrafficSpace>\n")
            f.write(f"      <tran:class>{sq['kind']}</tran:class>\n")
            f.write("    </tran:Square>\n")
            f.write("  </core:cityObjectMember>\n")

        # 6. WaterBody (BDOT10k OT_PTWP_A & OT_SWRM_L)
        for wb in waterbodies:
            wid = wb["gml_id"]
            f.write("  <core:cityObjectMember>\n")
            f.write(f'    <wtr:WaterBody gml:id="{wid}">\n')
            f.write(f"      <gml:name>{xml_esc(wb['name'])}</gml:name>\n")
            f.write(f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            f.write("      <core:lod2MultiSurface>\n")
            f.write(f'        <gml:MultiSurface gml:id="{wid}_MS" srsName="{SRS_NAME}" srsDimension="3">\n')
            pxml = make_shapely_poly_xml(f"{wid}_POLY", wb["poly"], wb["z_water"], "            ")
            if pxml:
                f.write("          <gml:surfaceMember>\n" + pxml + "          </gml:surfaceMember>\n")
            f.write("        </gml:MultiSurface>\n")
            f.write("      </core:lod2MultiSurface>\n")
            f.write(f"      <wtr:class>{xml_esc(wb['kind'])}</wtr:class>\n")
            f.write("    </wtr:WaterBody>\n")
            f.write("  </core:cityObjectMember>\n")

        # 7. Vegetation: PlantCover & SolitaryVegetationObject
        for pc in plant_covers:
            pid = pc["gml_id"]
            f.write("  <core:cityObjectMember>\n")
            f.write(f'    <veg:PlantCover gml:id="{pid}">\n')
            f.write(f"      <gml:name>{xml_esc(pc['name'])}</gml:name>\n")
            f.write(f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            f.write("      <core:lod2MultiSurface>\n")
            f.write(f'        <gml:MultiSurface gml:id="{pid}_MS" srsName="{SRS_NAME}" srsDimension="3">\n')
            pxml = make_shapely_poly_xml(f"{pid}_POLY", pc["poly"], lambda e, n: nmt.sample(e, n) + Z_OFF_LANDUSE, "            ")
            if pxml:
                f.write("          <gml:surfaceMember>\n" + pxml + "          </gml:surfaceMember>\n")
            f.write("        </gml:MultiSurface>\n")
            f.write("      </core:lod2MultiSurface>\n")
            f.write(f"      <veg:class>{xml_esc(pc['kind'])}</veg:class>\n")
            f.write(f'      <veg:averageHeight uom="m">{pc["avg_height"]:.2f}</veg:averageHeight>\n')
            f.write("    </veg:PlantCover>\n")
            f.write("  </core:cityObjectMember>\n")

        for tr in trees:
            tid = tr["gml_id"]
            f.write("  <core:cityObjectMember>\n")
            f.write(f'    <veg:SolitaryVegetationObject gml:id="{tid}">\n')
            f.write(f"      <gml:name>{xml_esc(tr['name'])}</gml:name>\n")
            f.write(f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            f.write(make_generic_attrs_xml({"source": tr["source"], "height_source": tr["height_source"]}, "      "))
            f.write("      <core:lod0Point>\n")
            f.write(f'        <gml:Point gml:id="{tid}_PT" srsName="{SRS_NAME}" srsDimension="3">\n')
            f.write(f"          <gml:pos>{tr['e']:.2f} {tr['n']:.2f} {tr['z']:.2f}</gml:pos>\n")
            f.write("        </gml:Point>\n")
            f.write("      </core:lod0Point>\n")
            f.write("      <veg:class>tree</veg:class>\n")
            f.write(f"      <veg:species>{xml_esc(tr['species'])}</veg:species>\n")
            f.write(f'      <veg:height uom="m">{tr["height"]:.2f}</veg:height>\n')
            f.write(f'      <veg:trunkDiameter uom="m">{tr["trunk_diameter"]:.2f}</veg:trunkDiameter>\n')
            f.write(f'      <veg:crownDiameter uom="m">{tr["crown_diameter"]:.2f}</veg:crownDiameter>\n')
            f.write("    </veg:SolitaryVegetationObject>\n")
            f.write("  </core:cityObjectMember>\n")

        # 8. LandUse (BDOT10k)
        for lu in land_uses:
            lid = lu["gml_id"]
            f.write("  <core:cityObjectMember>\n")
            f.write(f'    <luse:LandUse gml:id="{lid}">\n')
            f.write(f"      <gml:name>{xml_esc(lu['name'])}</gml:name>\n")
            f.write(f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            f.write("      <core:lod2MultiSurface>\n")
            f.write(f'        <gml:MultiSurface gml:id="{lid}_MS" srsName="{SRS_NAME}" srsDimension="3">\n')
            pxml = make_shapely_poly_xml(f"{lid}_POLY", lu["poly"], lambda e, n: nmt.sample(e, n) + Z_OFF_LANDUSE, "            ")
            if pxml:
                f.write("          <gml:surfaceMember>\n" + pxml + "          </gml:surfaceMember>\n")
            f.write("        </gml:MultiSurface>\n")
            f.write("      </core:lod2MultiSurface>\n")
            f.write(f"      <luse:class>{xml_esc(lu['kind'])}</luse:class>\n")
            f.write(f"      <luse:function>{xml_esc(lu['function'])}</luse:function>\n")
            f.write("    </luse:LandUse>\n")
            f.write("  </core:cityObjectMember>\n")

        # 9. CityFurniture
        for fr in furniture:
            fid = fr["gml_id"]
            f.write("  <core:cityObjectMember>\n")
            f.write(f'    <frn:CityFurniture gml:id="{fid}">\n')
            f.write(f"      <gml:name>{xml_esc(fr['name'])}</gml:name>\n")
            f.write(f"      <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            f.write(make_generic_attrs_xml({"source": fr["source"]}, "      "))
            f.write("      <core:lod0Point>\n")
            f.write(f'        <gml:Point gml:id="{fid}_PT" srsName="{SRS_NAME}" srsDimension="3">\n')
            f.write(f"          <gml:pos>{fr['e']:.2f} {fr['n']:.2f} {fr['z']:.2f}</gml:pos>\n")
            f.write("        </gml:Point>\n")
            f.write("      </core:lod0Point>\n")
            f.write(f"      <frn:class>{xml_esc(fr['kind'])}</frn:class>\n")
            f.write(f"      <frn:function>{xml_esc(fr['function'])}</frn:function>\n")
            f.write("    </frn:CityFurniture>\n")
            f.write("  </core:cityObjectMember>\n")

        f.write("</core:CityModel>\n")

    gml_size = os.path.getsize(gml_path)
    print(f"   Saved CityGML 3.0: {gml_size / 1024:.1f} KB ({tri_count} TIN triangles)")

    # -----------------------------------------------------------------------
    # EXPORT COMPACT 3D VIEWER SCENE JSON (with exact triangulated meshes!)
    # -----------------------------------------------------------------------
    print("13. Exporting viewer/scene_data.json & orthophoto...")
    shutil.copyfile(os.path.join(EXT_DIR, "ortho_mokotow_corridor.jpg"), os.path.join(VIEWER_DIR, "ortho_bbox.jpg"))

    viewer_buildings = []
    for b in buildings:
        ext_ccw = orient_ccw_ring(b["poly"].exterior.coords)
        # Roof triangulation (supports polygons with interior courtyards!)
        roof_verts, roof_tris = triangulate_shapely_polygon(b["poly"], b["z_roof"], center_e, center_n)
        holes_fp = [
            [[round(e - center_e, 3), round(-(n - center_n), 3)] for e, n in reversed(orient_ccw_ring(intr.coords))]
            for intr in b["poly"].interiors
            if len(orient_ccw_ring(intr.coords)) >= 3
        ]
        ph_out = []
        for ph in b["penthouses"]:
            p_ext = orient_ccw_ring(ph["poly"].exterior.coords)
            rv, rt = triangulate_shapely_polygon(ph["poly"], ph["z_top"], center_e, center_n)
            ph_out.append({
                "footprint": [[round(e - center_e, 3), round(-(n - center_n), 3)] for e, n in p_ext],
                "roof_verts": rv,
                "roof_tris": rt,
                "y_base": round(ph["z_base"] - Z_REF, 3),
                "y_top": round(ph["z_top"] - Z_REF, 3),
            })
        c_pt = b["poly"].centroid
        viewer_buildings.append({
            "id": b["gml_id"],
            "module": "bldg:Building",
            "name": b["name"],
            "category": b["category"],
            "function": b["function"],
            "storeys": b["storeys"],
            "condition": b["condition"],
            "roof_shape": b["roof_shape"],
            "height": b["height"],
            "z_ground": b["z_ground_min"],
            "z_roof": b["z_roof"],
            "center_2180": [round(c_pt.x, 2), round(c_pt.y, 2)],
            "footprint": [[round(e - center_e, 3), round(-(n - center_n), 3)] for e, n in ext_ccw],
            "holes": holes_fp,
            "roof_verts": roof_verts,
            "roof_tris": roof_tris,
            "y_base": round(b["z_ground_min"] - Z_REF, 3),
            "y_top": round(b["z_roof"] - Z_REF, 3),
            "penthouses": ph_out,
            "attrs": b["attrs"],
        })

    # Roads: pre-triangulated clipped ribbons draped at exact Z + 0.06 m!
    viewer_roads = []
    for idx, sec in enumerate(trimmed_roads, start=1):
        verts, tris = triangulate_shapely_polygon(
            sec["ribbon_poly"], lambda e, n: nmt.sample(e, n) + Z_OFF_ROAD, center_e, center_n, densify_step=8.0
        )
        if not tris:
            continue
        c_line = shapely.segmentize(sec["trimmed_line"], max_segment_length=8.0)
        center_pts = [to_local(e, n, nmt.sample(e, n) + Z_OFF_ROAD_MARK) for e, n in c_line.coords]
        viewer_roads.append({
            "id": f"TRAN_ROAD_SEG_{idx:03d}",
            "module": "tran:Road / tran:TrafficArea",
            "name": sec["street"],
            "klasa": sec["klasa"],
            "material": sec["material"],
            "width_m": sec["width_m"],
            "lanes": sec["lanes"],
            "bus_lanes": sec["bus_lanes"],
            "oneway": sec["oneway"],
            "maxspeed": sec["maxspeed"],
            "turn_lanes": sec["turn_lanes"],
            "bdot_version": sec["bdot_version"],
            "osm_way_id": sec["osm_way_id"],
            "osm_timestamp": sec["osm_timestamp"],
            "osm_newer_than_bdot": sec["osm_newer_than_bdot"],
            "osm_applied_attrs": sec["osm_applied_attrs"],
            "trim_start_m": sec["trim_start_m"],
            "trim_end_m": sec["trim_end_m"],
            "z_offset": Z_OFF_ROAD,
            "verts": verts,
            "tris": tris,
            "center": center_pts,
        })

    # Intersections (tran:Intersection, Z + 0.06 m)
    viewer_intersections = []
    for isec in intersections:
        verts, tris = triangulate_shapely_polygon(
            isec["poly"], lambda e, n: nmt.sample(e, n) + Z_OFF_ROAD, center_e, center_n, densify_step=6.0
        )
        if not tris:
            continue
        viewer_intersections.append({
            "id": isec["gml_id"],
            "module": "tran:Intersection / tran:TrafficArea",
            "name": isec["name"],
            "streets": isec["streets"],
            "degree": isec["degree"],
            "center_2180": [round(isec["center"][0], 2), round(isec["center"][1], 2)],
            "z_offset": Z_OFF_ROAD,
            "verts": verts,
            "tris": tris,
        })

    # Footpaths / Cycleways (Z + 0.045 m)
    viewer_paths = []
    for ap in aux_paths:
        verts, tris = triangulate_shapely_polygon(
            ap["poly"], lambda e, n: nmt.sample(e, n) + Z_OFF_FOOTPATH, center_e, center_n, densify_step=8.0
        )
        if not tris:
            continue
        viewer_paths.append({
            "id": ap["gml_id"],
            "module": "tran:AuxiliaryTrafficArea",
            "name": f"{'Droga rowerowa' if ap['kind']=='cycleway' else 'Ciąg pieszy'} ({ap['rodzaj']})",
            "kind": ap["kind"],
            "material": ap["material"],
            "z_offset": Z_OFF_FOOTPATH,
            "verts": verts,
            "tris": tris,
        })

    # Tramway (Z + 0.09 m, rails Z + 0.12 m)
    viewer_trams = []
    for ts in tram_sections:
        verts, tris = triangulate_shapely_polygon(
            ts["poly"], lambda e, n: nmt.sample(e, n) + Z_OFF_TRAM, center_e, center_n, densify_step=6.0
        )
        if not tris:
            continue
        rails_local = [
            [to_local(e, n, nmt.sample(e, n) + Z_OFF_TRAM_RAIL) for e, n in rail]
            for rail in ts["rails"]
        ]
        viewer_trams.append({
            "id": ts["gml_id"],
            "module": "tran:Railway / tran:TrafficArea",
            "name": ts["name"],
            "tracks": ts["tracks"],
            "electrified": ts["electrified"],
            "bdot_version": ts["bdot_version"],
            "z_offset": Z_OFF_TRAM,
            "verts": verts,
            "tris": tris,
            "rails": rails_local,
        })

    # Transport areas / Plazas (OT_PTKM_A + OT_PTPL_A, Z + 0.03 m)
    viewer_squares = []
    for sq in squares:
        verts, tris = triangulate_shapely_polygon(
            sq["poly"], lambda e, n: nmt.sample(e, n) + Z_OFF_PTKM, center_e, center_n, densify_step=12.0
        )
        if not tris:
            continue
        c_pt = sq["poly"].centroid
        viewer_squares.append({
            "id": sq["gml_id"],
            "module": "tran:Square (OT_PTKM_A / OT_PTPL_A)",
            "name": sq["name"],
            "kind": sq["kind"],
            "source": sq["source"],
            "material": sq["material"],
            "holes_count": sq["holes_count"],
            "z_offset": Z_OFF_PTKM,
            "center_2180": [round(c_pt.x, 2), round(c_pt.y, 2)],
            "verts": verts,
            "tris": tris,
        })

    def pack_poly_list(items, mod, z_fn_factory, dens=12.0):
        out = []
        for it in items:
            z_fn = z_fn_factory(it)
            verts, tris = triangulate_shapely_polygon(it["poly"], z_fn, center_e, center_n, densify_step=dens)
            if not tris:
                continue
            c_pt = it["poly"].centroid
            out.append({
                "id": it["gml_id"],
                "module": mod,
                "name": it["name"],
                "kind": it.get("kind", ""),
                "material": it.get("function", it.get("kind", "")),
                "center_2180": [round(c_pt.x, 2), round(c_pt.y, 2)],
                "verts": verts,
                "tris": tris,
            })
        return out

    scene = {
        "meta": {
            "title": "Warszawa Mokotów (OT_ADMS_A) — Model 3D CityGML 3.0",
            "crs": SRS_NAME,
            "adms_unit": mokotow_meta,
            "bbox_2180": {"ll_n": round(n_min, 2), "ll_e": round(e_min, 2), "ur_n": round(n_max, 2), "ur_e": round(e_max, 2)},
            "width_m": round(width_m, 2),
            "height_m": round(height_m, 2),
            "center_e": round(center_e, 2),
            "center_n": round(center_n, 2),
            "z_ref": Z_REF,
            "z_min_terrain": z_min_terrain,
            "z_max_terrain": z_max_terrain,
            "z_max_scene": z_max_all,
            "z_hierarchy": {
                "terrain_nmt": Z_OFF_TERRAIN,
                "landuse_plantcover": Z_OFF_LANDUSE,
                "ptkm_plazas": Z_OFF_PTKM,
                "footpaths": Z_OFF_FOOTPATH,
                "roads_intersections": Z_OFF_ROAD,
                "tramways": Z_OFF_TRAM,
            },
            "geometry_master": "BDOT10k (OT_BUBD_A, OT_SKJZ_L, OT_SKTR_L, OT_PTKM_A, OT_PTPL_A, OT_SKRP_L)",
            "osm_role": "Attribute-only dictionary (applied if missing in BDOT10k or osm_timestamp > bdot_version)",
            "created": CREATION_DATE,
            "gml_file": "../output/warszawa_mokotow_citygml3.gml",
            "gml_size_kb": round(gml_size / 1024, 1),
            "counts": {
                "buildings": len(viewer_buildings),
                "roads": len(roads_grouped),
                "road_segments": len(viewer_roads),
                "intersections": len(viewer_intersections),
                "foot_cycle_paths": len(viewer_paths),
                "tram_sections": len(viewer_trams),
                "ptkm_plazas": len(viewer_squares),
                "waterbodies": len(waterbodies),
                "plant_covers": len(plant_covers),
                "trees": len(trees),
                "land_uses": len(land_uses),
                "city_furniture": len(furniture),
                "tin_triangles_gml": tri_count,
                "osm_attr_enriched_roads": osm_merged_count,
                "osm_newer_than_bdot_roads": osm_newer_count,
            },
        },
        "terrain": {"cols": v_cols, "rows": v_rows, "elev": elev_grid},
        "buildings": viewer_buildings,
        "roads": viewer_roads,
        "intersections": viewer_intersections,
        "paths": viewer_paths,
        "trams": viewer_trams,
        "squares": viewer_squares,
        "waterbodies": pack_poly_list(waterbodies, "wtr:WaterBody", lambda it: it["z_water"], dens=10.0),
        "plant_covers": pack_poly_list(plant_covers, "veg:PlantCover", lambda it: (lambda e, n: nmt.sample(e, n) + Z_OFF_LANDUSE), dens=14.0),
        "land_uses": pack_poly_list(land_uses, "luse:LandUse", lambda it: (lambda e, n: nmt.sample(e, n) + Z_OFF_LANDUSE), dens=14.0),
        "trees": [
            {
                "id": t["gml_id"], "module": "veg:SolitaryVegetationObject", "name": t["name"],
                "pos": to_local(t["e"], t["n"], t["z"]),
                "e": t["e"], "n": t["n"], "z": t["z"],
                "height": t["height"], "crown": t["crown_diameter"], "trunk": t["trunk_diameter"],
                "species": t["species"], "source": t["source"], "height_source": t["height_source"],
            }
            for t in trees
        ],
        "furniture": [
            {
                "id": fr["gml_id"], "module": "frn:CityFurniture", "name": fr["name"],
                "kind": fr["kind"], "function": fr["function"],
                "pos": to_local(fr["e"], fr["n"], fr["z"]),
                "e": fr["e"], "n": fr["n"], "z": fr["z"], "source": fr["source"],
            }
            for fr in furniture
        ],
    }

    scene_path = os.path.join(VIEWER_DIR, "scene_data.json")
    with open(scene_path, "w", encoding="utf-8") as f:
        json.dump(scene, f, ensure_ascii=False, separators=(",", ":"))
    print(f"   Saved viewer/scene_data.json: {os.path.getsize(scene_path) / 1024:.1f} KB")
    print("DONE! Summary counts:", json.dumps(scene["meta"]["counts"], indent=2))


if __name__ == "__main__":
    main()
