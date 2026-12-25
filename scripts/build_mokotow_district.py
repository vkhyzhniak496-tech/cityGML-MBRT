"""
Build the FULL-DISTRICT OGC CityGML 3.0 3D model and ultra-fast binary WebGL 3D visualization
for the ENTIRE administrative district of Mokotow (Warsaw) defined by BDOT10k OT_ADMS_A (35.39 km^2).

Focus: 3D Buildings (bldg:Building) & Transportation Corridors (tran:Road, tran:Section,
tran:Intersection, tran:Railway, tran:Square, tran:AuxiliaryTrafficSpace), draped on real
GUGiK NMT (PL-EVRF2007-NH) with real GUGiK NMPT LiDAR heights and OSM timestamp-checked
attribute enrichment.

Architecture:
  - Spatial boundary: 100% driven by BDOT10k OT_ADMS_A ('Mokotów', 1209 vertices, 35.39 km^2)
    with GEOS ST_Intersection clipping of every layer.
  - Master Geometry: 100% BDOT10k (OT_BUBD_A, OT_SKJZ_L, OT_SKTR_L, OT_PTKM_A, OT_PTPL_A,
    OT_SKRP_L, OT_PTWP_A, OT_OIKM_P). Zero road/rail/building geometries from OSM.
  - OSM Attribute Dictionary: lanes, bus_lanes/psv:lanes, oneway, maxspeed, building names,
    applied ONLY when missing in BDOT10k OR when OSM `timestamp` > BDOT10k `wersja`.
  - Rigid Z-offset hierarchy (anti-Z-fighting):
      Terrain NMT + Orthophoto:           Z + 0.00 m
      OT_PTKM_A / OT_PTPL_A (with holes): Z + 0.03 m
      OT_SKRP_L (footpaths/cycleways):    Z + 0.045 m
      OT_SKJZ_L + tran:Intersection:      Z + 0.06 m
      OT_SKTR_L (tramways/railways):      Z + 0.09 m (rails Z + 0.12 m)
  - Binary packed WebGL geometry (viewer/mokotow_mesh.bin + viewer/mokotow_meta.json)
    for locked 60 FPS rendering of 13,400+ buildings and 6,100+ road segments (~15 draw calls)
    with O(1) click-picking for EVERY individual building, road, intersection, tram & stop!
"""
import collections
import datetime
import json
import math
import os
import re
import shutil
import struct
import time
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_esc
import zipfile

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.ops import substring, unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXT_DIR = os.path.join(ROOT_DIR, "data", "external")
OUT_DIR = os.path.join(ROOT_DIR, "output")
VIEWER_DIR = os.path.join(ROOT_DIR, "viewer")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(VIEWER_DIR, exist_ok=True)

Z_OFF_TERRAIN = 0.00
Z_OFF_PTKM = 0.03
Z_OFF_FOOTPATH = 0.045
Z_OFF_ROAD = 0.06
Z_OFF_TRAM = 0.09
Z_OFF_TRAM_RAIL = 0.12

Z_REF = 80.0
CREATION_DATE = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
SRS_NAME = "urn:ogc:def:crs,crs:EPSG::2180,crs:EPSG::9651"
GML_NS = "http://www.opengis.net/gml/3.2"
OT_NS = "urn:gugik:specyfikacje:gmlas:bazaDanychObiektowTopograficznych10k:2.0"
NS = {"gml": GML_NS, "ot": OT_NS}


def log(msg):
    print(msg, flush=True)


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
        self.grid = np.loadtxt(lines[data_start:], dtype=np.float32)
        self.nrows, self.ncols = self.grid.shape
        self.xll = self.hdr["xllcorner"]
        self.yll = self.hdr["yllcorner"]
        self.dx = self.hdr.get("dx", self.hdr.get("cellsize", 5.0))
        self.dy = self.hdr.get("dy", self.hdr.get("cellsize", 5.0))

    def sample(self, e, n):
        fx = (e - self.xll) / self.dx - 0.5
        fy = self.nrows - 1 - ((n - self.yll) / self.dy - 0.5)
        fx = max(0.0, min(self.ncols - 1.0001, fx))
        fy = max(0.0, min(self.nrows - 1.0001, fy))
        c0 = int(fx)
        r0 = int(fy)
        c1 = min(c0 + 1, self.ncols - 1)
        r1 = min(r0 + 1, self.nrows - 1)
        tx = fx - c0
        ty = fy - r0
        g = self.grid
        return float(
            (1 - tx) * (1 - ty) * g[r0, c0]
            + tx * (1 - ty) * g[r0, c1]
            + (1 - tx) * ty * g[r1, c0]
            + tx * ty * g[r1, c1]
        )

    def sample_box_stats(self, e0, n0, e1, n1):
        """Fast vectorized NumPy slice for a building's bounding box."""
        c0 = max(0, int((e0 - self.xll) / self.dx))
        c1 = min(self.ncols - 1, int((e1 - self.xll) / self.dx))
        r1 = min(self.nrows - 1, int(self.nrows - 1 - (n0 - self.yll) / self.dy))
        r0 = max(0, int(self.nrows - 1 - (n1 - self.yll) / self.dy))
        if r0 > r1:
            r0, r1 = r1, r0
        if c0 > c1:
            c0, c1 = c1, c0
        return self.grid[r0:r1 + 1, c0:c1 + 1]


# ---------------------------------------------------------------------------
# Fast Geometry & Triangulation Utilities
# ---------------------------------------------------------------------------
def parse_poslist(text):
    nums = [float(x) for x in text.split()]
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]


def iter_polygons(geom, min_area=1.0):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        if geom.area >= min_area:
            yield geom
    elif isinstance(geom, MultiPolygon):
        for g in geom.geoms:
            if g.area >= min_area:
                yield g
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from iter_polygons(g, min_area)


def iter_lines(geom, min_len=0.5):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        if geom.length >= min_len:
            yield geom
    elif isinstance(geom, MultiLineString):
        for g in geom.geoms:
            if g.length >= min_len:
                yield g
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from iter_lines(g, min_len)


def orient_ccw_ring(coords):
    pts = list(coords)
    if len(pts) > 1 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-5:
        pts = pts[:-1]
    cleaned = []
    for p in pts:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 0.05:
            cleaned.append((float(p[0]), float(p[1])))
    if len(cleaned) > 1 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) < 0.05:
        cleaned.pop()
    if len(cleaned) < 3:
        return []
    a = sum(
        cleaned[i][0] * cleaned[(i + 1) % len(cleaned)][1]
        - cleaned[(i + 1) % len(cleaned)][0] * cleaned[i][1]
        for i in range(len(cleaned))
    )
    if a < 0:
        cleaned.reverse()
    return cleaned


def fast_ear_clip(poly):
    """Fast ear-clipping for simple 0-hole CCW 2D polygons (great for 13,400 buildings!)."""
    n = len(poly)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]
    if n == 4:
        # Check convexity quickly
        def cr(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if cr(poly[0], poly[1], poly[2]) > 0 and cr(poly[1], poly[2], poly[3]) > 0 and cr(poly[2], poly[3], poly[0]) > 0 and cr(poly[3], poly[0], poly[1]) > 0:
            return [(0, 1, 2), (0, 2, 3)]

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def in_tri(p, a, b, c):
        return cross(a, b, p) >= -1e-7 and cross(b, c, p) >= -1e-7 and cross(c, a, p) >= -1e-7

    idx = list(range(n))
    tris = []
    guard = 0
    max_g = n * n + 10
    while len(idx) > 3 and guard < max_g:
        guard += 1
        found = False
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if cross(a, b, c) <= 1e-6:
                continue
            ok = True
            for j in idx:
                if j != i0 and j != i1 and j != i2 and in_tri(poly[j], a, b, c):
                    ok = False
                    break
            if ok:
                tris.append((i0, i1, i2))
                idx.pop(k)
                found = True
                break
        if not found:
            tris.append((idx[0], idx[1], idx[2]))
            idx.pop(1)
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def triangulate_polygon_to_tris_2d(poly, densify_step=None):
    """Return list of CCW 2D triangle coordinate triples [(e0,n0),(e1,n1),(e2,n2)]."""
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return []
    out = []
    for sub in iter_polygons(poly, 0.25):
        if len(sub.interiors) == 0 and densify_step is None and len(sub.exterior.coords) <= 32:
            ring = orient_ccw_ring(sub.exterior.coords)
            if len(ring) >= 3:
                for i0, i1, i2 in fast_ear_clip(ring):
                    out.append((ring[i0], ring[i1], ring[i2]))
                continue
        p_use = shapely.segmentize(sub, max_segment_length=densify_step) if densify_step else sub
        try:
            cdt = shapely.constrained_delaunay_triangles(p_use)
        except Exception:
            cdt = shapely.constrained_delaunay_triangles(p_use.buffer(0))
        for tri in cdt.geoms:
            coords = list(tri.exterior.coords)[:3]
            if len(coords) < 3:
                continue
            area2 = (coords[1][0] - coords[0][0]) * (coords[2][1] - coords[0][1]) - (coords[1][1] - coords[0][1]) * (coords[2][0] - coords[0][0])
            if abs(area2) < 1e-5:
                continue
            if area2 < 0:
                coords = [coords[0], coords[2], coords[1]]
            out.append((coords[0], coords[1], coords[2]))
    return out


def polyline_to_ribbon_strips(line, half_width, densify_step=20.0):
    """Fast mitered left/right ribbon strips + Polygon for a LineString."""
    line_d = shapely.segmentize(line, max_segment_length=densify_step) if line.length > densify_step else line
    pts = list(line_d.coords)
    clean = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 0.25:
            clean.append(p)
    if len(clean) < 2:
        return None, [], []
    left_pts, right_pts = [], []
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
    return left_pts, right_pts, clean


# ---------------------------------------------------------------------------
# Load OT_ADMS_A Mokotów + Osiedla + Clipped BDOT10k Layers
# ---------------------------------------------------------------------------
def load_mokotow_and_osiedla(zf):
    root = ET.fromstring(zf.read("PL.PZGiK.330.1465/BDOT10k/PL.PZGiK.330.1465__OT_ADMS_A.xml"))
    mok_poly = None
    mok_meta = None
    other = []
    for fm in root.findall("gml:featureMember", NS):
        f = list(fm)[0]
        nm = f.findtext("ot:nazwa", "", NS)
        pl = f.find(".//gml:exterior//gml:posList", NS)
        if pl is None:
            continue
        ext = parse_poslist(pl.text)
        poly = Polygon(ext).buffer(0)
        if nm == "Mokotów":
            mok_poly = poly
            mok_meta = {
                "nazwa": "Mokotów",
                "lokalnyId": f.findtext("ot:lokalnyId", "", NS),
                "wersja": f.findtext("ot:wersja", "", NS),
                "area_km2": round(poly.area / 1e6, 2),
                "vertices": len(ext),
                "bounds": [round(v, 2) for v in poly.bounds],
            }
        elif nm != "Warszawa":
            other.append((nm, poly))

    osiedla = []
    for nm, p in other:
        if p.intersects(mok_poly) and p.intersection(mok_poly).area > 0.4 * p.area:
            clipped = p.intersection(mok_poly)
            c = clipped.centroid
            osiedla.append({"name": nm, "poly": clipped, "prep": prep(clipped), "center": (round(c.x, 1), round(c.y, 1))})
    # Sort smaller/specific osiedla first so 'Stegny' beats 'Dolny Mokotów'
    osiedla.sort(key=lambda x: x["poly"].area)
    return mok_poly, mok_meta, osiedla


def load_bdot_clipped(zf, layer, mok_poly, prep_mok):
    fname = f"PL.PZGiK.330.1465/BDOT10k/PL.PZGiK.330.1465__{layer}.xml"
    if fname not in zf.namelist():
        return []
    e0, n0, e1, n1 = mok_poly.bounds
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
                    holes = []
                    for ipl in poly_el.findall(".//gml:interior//gml:posList", NS):
                        if not ipl.text:
                            continue
                        hpts = parse_poslist(ipl.text)
                        hes = [p[0] for p in hpts]
                        hns = [p[1] for p in hpts]
                        if not (max(hes) < e0 or min(hes) > e1 or max(hns) < n0 or min(hns) > n1) and len(hpts) >= 4:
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
        if not prep_mok.intersects(geom):
            continue
        # Fast path: if completely inside Mokotów, no intersection clipping cost needed!
        if prep_mok.contains(geom):
            clipped = geom
        else:
            try:
                clipped = geom.intersection(mok_poly)
            except Exception:
                clipped = geom.buffer(0).intersection(mok_poly)
        if clipped.is_empty:
            continue
        features.append({"id": gid, "geom": clipped, "props": props})
    return features


# ---------------------------------------------------------------------------
# OSM Attribute-Only Dictionary (with Timestamps)
# ---------------------------------------------------------------------------
def load_osm_dictionary():
    path = os.path.join(EXT_DIR, "osm_mokotow_full_meta.json")
    if not os.path.exists(path):
        path = os.path.join(EXT_DIR, "osm_mokotow_meta.json")
    if not os.path.exists(path):
        return {"roads": [], "road_tree": None, "buildings": [], "bldg_tree": None, "metro": []}

    with open(path, "r", encoding="utf-8") as f:
        osm = json.load(f)

    nodes = {}
    metro = []
    for el in osm["elements"]:
        if el["type"] == "node":
            e, n = wgs84_to_2180(el["lat"], el["lon"])
            tags = el.get("tags", {})
            nodes[el["id"]] = (e, n)
            if tags.get("station") == "subway" and tags.get("name"):
                metro.append({"name": tags["name"], "e": e, "n": n, "osm_id": f"node/{el['id']}"})

    roads, bldgs = [], []
    for el in osm["elements"]:
        if el["type"] != "way":
            continue
        tags = el.get("tags", {})
        if not tags:
            continue
        pts = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
        if len(pts) < 2:
            continue
        rec = {
            "osm_id": f"way/{el['id']}",
            "timestamp": el.get("timestamp", ""),
            "dt": parse_iso_dt(el.get("timestamp", "")),
            "tags": tags,
        }
        if "highway" in tags:
            rec["geom"] = LineString(pts)
            roads.append(rec)
        if "building" in tags and "name" in tags and len(pts) >= 4:
            p = Polygon(pts)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty:
                rec["geom"] = p
                bldgs.append(rec)

    return {
        "roads": roads,
        "road_tree": STRtree([r["geom"] for r in roads]) if roads else None,
        "buildings": bldgs,
        "bldg_tree": STRtree([b["geom"] for b in bldgs]) if bldgs else None,
        "metro": metro,
    }


def line_dir_unit(line):
    c0, c1 = line.coords[0], line.coords[-1]
    dx, dy = c1[0] - c0[0], c1[1] - c0[1]
    ln = math.hypot(dx, dy)
    return (dx / ln, dy / ln) if ln > 1e-6 else (1.0, 0.0)


def enrich_road_from_osm(line, props, osm_dict):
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
        "lanes": "", "bus_lanes": "", "oneway": "", "maxspeed": "",
        "bdot_version": bdot_ver,
        "osm_way_id": "", "osm_timestamp": "", "osm_newer": False, "osm_applied": "",
    }
    tree = osm_dict["road_tree"]
    if tree is None:
        return res

    mid = line.interpolate(0.5, normalized=True)
    cands = tree.query(mid.buffer(15.0))
    if len(cands) == 0:
        return res
    u_b = line_dir_unit(line)
    best, best_sc = None, 1e9
    for ci in cands:
        rec = osm_dict["roads"][int(ci)]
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
        tags.get("busway") or tags.get("busway:right") or tags.get("busway:left")
        or tags.get("bus:lanes") or tags.get("bus:lanes:forward") or tags.get("bus:lanes:backward")
        or tags.get("psv:lanes") or tags.get("psv:lanes:forward") or tags.get("psv:lanes:backward")
        or tags.get("lanes:bus") or tags.get("lanes:psv") or ""
    )
    for k, v in [("lanes", tags.get("lanes", "")), ("bus_lanes", bus_val), ("oneway", tags.get("oneway", "")), ("maxspeed", tags.get("maxspeed", ""))]:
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


# ---------------------------------------------------------------------------
# Topological Road Trimming & tran:Intersection Generation (District Scale)
# ---------------------------------------------------------------------------
def build_trimmed_roads_and_intersections(raw_segs):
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

    trim_start = [0.0] * len(raw_segs)
    trim_end = [0.0] * len(raw_segs)
    junction_nodes = {}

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
        junction_nodes[nkey] = {"coord": node_coords[nkey], "branches": branches, "deg": deg, "max_w": max_w}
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
            setback = min(req, L * 0.43, 14.0)
            if end_which == 0:
                trim_start[seg_idx] = max(trim_start[seg_idx], setback)
            else:
                trim_end[seg_idx] = max(trim_end[seg_idx], setback)

    junction_ring_pts = collections.defaultdict(list)
    trimmed = []
    for idx, seg in enumerate(raw_segs):
        line = seg["line"]
        L = line.length
        ts, te = trim_start[idx], trim_end[idx]
        coords = list(line.coords)
        k0, k1 = snap_key(coords[0]), snap_key(coords[-1])
        hw = seg["half_w"]

        if k0 in junction_nodes:
            vc = junction_nodes[k0]["coord"]
            pt_t = line.interpolate(min(ts, L * 0.47))
            pt_n = line.interpolate(min(ts + 0.5, L))
            dx, dy = pt_n.x - pt_t.x, pt_n.y - pt_t.y
            ln = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / ln, dx / ln
            for pe in ((pt_t.x + nx * hw, pt_t.y + ny * hw), (pt_t.x - nx * hw, pt_t.y - ny * hw)):
                junction_ring_pts[k0].append((math.atan2(pe[1] - vc[1], pe[0] - vc[0]), pe))

        if k1 in junction_nodes:
            vc = junction_nodes[k1]["coord"]
            pt_t = line.interpolate(max(0.0, L - min(te, L * 0.47)))
            pt_p = line.interpolate(max(0.0, L - min(te + 0.5, L)))
            dx, dy = pt_t.x - pt_p.x, pt_t.y - pt_p.y
            ln = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / ln, dx / ln
            for pe in ((pt_t.x + nx * hw, pt_t.y + ny * hw), (pt_t.x - nx * hw, pt_t.y - ny * hw)):
                junction_ring_pts[k1].append((math.atan2(pe[1] - vc[1], pe[0] - vc[0]), pe))

        if ts + te >= L - 0.6:
            continue
        sub = substring(line, ts, L - te)
        if sub.length < 0.6:
            continue
        left_pts, right_pts, center_pts = polyline_to_ribbon_strips(sub, hw, densify_step=22.0)
        if len(left_pts) < 2:
            continue
        s_out = dict(seg)
        s_out["left"] = left_pts
        s_out["right"] = right_pts
        s_out["center"] = center_pts
        s_out["trim_s"] = round(ts, 1)
        s_out["trim_e"] = round(te, 1)
        trimmed.append(s_out)

    intersections = []
    for j_idx, (nkey, jinfo) in enumerate(junction_nodes.items(), start=1):
        ring_items = junction_ring_pts.get(nkey, [])
        if len(ring_items) < 3:
            continue
        ring_items.sort(key=lambda x: x[0])
        pts = [p for _, p in ring_items]
        jpoly = Polygon(pts)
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


# ---------------------------------------------------------------------------
# Binary Mesh Packer (for 60 FPS WebGL across 35.39 km^2!)
# ---------------------------------------------------------------------------
class BinaryPacker:
    def __init__(self):
        self.chunks = []
        self.offset = 0
        self.toc = {}

    def add_array(self, name, arr):
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        # 4-byte align
        pad = (4 - (len(raw) % 4)) % 4
        if pad:
            raw += b"\x00" * pad
        self.toc[name] = {
            "offset": self.offset,
            "count": int(arr_c.size),
            "dtype": str(arr_c.dtype),
            "bytes": len(arr_c.tobytes()),
        }
        self.chunks.append(raw)
        self.offset += len(raw)

    def write(self, path):
        with open(path, "wb") as f:
            for ch in self.chunks:
                f.write(ch)
        return self.offset


# ---------------------------------------------------------------------------
# CityGML 3.0 XML Stream Helpers
# ---------------------------------------------------------------------------
def fmt_pos3(pts):
    return " ".join(f"{x:.1f} {y:.1f} {z:.1f}" for x, y, z in pts)


def write_poly_xml(f, pid, ext_3d, holes_3d=None, ind="            "):
    ring = list(ext_3d)
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    f.write(f'{ind}<gml:Polygon gml:id="{pid}" srsName="{SRS_NAME}" srsDimension="3"><gml:exterior><gml:LinearRing><gml:posList>{fmt_pos3(ring)}</gml:posList></gml:LinearRing></gml:exterior>')
    for h in (holes_3d or []):
        hr = list(h)
        if len(hr) < 3:
            continue
        if hr[0] != hr[-1]:
            hr.append(hr[0])
        f.write(f'<gml:interior><gml:LinearRing><gml:posList>{fmt_pos3(hr)}</gml:posList></gml:LinearRing></gml:interior>')
    f.write("</gml:Polygon>\n")


def write_gen_attrs(f, attrs, ind="      "):
    for k, v in attrs.items():
        if v is None or str(v).strip() == "":
            continue
        ke = xml_esc(str(k))
        if isinstance(v, bool):
            f.write(f"{ind}<core:genericAttribute><gen:StringAttribute><gen:name>{ke}</gen:name><gen:value>{'true' if v else 'false'}</gen:value></gen:StringAttribute></core:genericAttribute>\n")
        elif isinstance(v, int):
            f.write(f"{ind}<core:genericAttribute><gen:IntAttribute><gen:name>{ke}</gen:name><gen:value>{v}</gen:value></gen:IntAttribute></core:genericAttribute>\n")
        elif isinstance(v, float):
            f.write(f"{ind}<core:genericAttribute><gen:DoubleAttribute><gen:name>{ke}</gen:name><gen:value>{v:.2f}</gen:value></gen:DoubleAttribute></core:genericAttribute>\n")
        else:
            f.write(f"{ind}<core:genericAttribute><gen:StringAttribute><gen:name>{ke}</gen:name><gen:value>{xml_esc(str(v))}</gen:value></gen:StringAttribute></core:genericAttribute>\n")


# ---------------------------------------------------------------------------
# Main Full-District Pipeline
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    log("1. Loading OT_ADMS_A ('Mokotów') administrative polygon & 16 osiedla...")
    zf = zipfile.ZipFile(os.path.join(ROOT_DIR, "data", "1465_GML.zip"))
    mok_poly, mok_meta, osiedla = load_mokotow_and_osiedla(zf)
    prep_mok = prep(mok_poly)
    e_min, n_min, e_max, n_max = mok_poly.bounds
    center_e = (e_min + e_max) / 2.0
    center_n = (n_min + n_max) / 2.0
    width_m = e_max - e_min
    height_m = n_max - n_min
    log(f"   Mokotów: {mok_meta['area_km2']} km^2 ({width_m:.0f} x {height_m:.0f} m), {len(osiedla)} osiedla")

    log("2. Loading full-district GUGiK NMT mosaic + 1m LiDAR corridor calibration...")
    nmt = RasterGrid(os.path.join(EXT_DIR, "nmt_mokotow_full.asc"))
    nmpt_hi_path = os.path.join(EXT_DIR, "nmpt_mokotow_corridor.asc")
    nmt_hi_path = os.path.join(EXT_DIR, "nmt_mokotow_corridor.asc")
    nmpt_hi = RasterGrid(nmpt_hi_path) if os.path.exists(nmpt_hi_path) else None
    nmt_hi = RasterGrid(nmt_hi_path) if os.path.exists(nmt_hi_path) else None
    if nmpt_hi is not None:
        hi_e0 = nmpt_hi.xll + 2.0
        hi_n0 = nmpt_hi.yll + 2.0
        hi_e1 = nmpt_hi.xll + nmpt_hi.ncols * nmpt_hi.dx - 2.0
        hi_n1 = nmpt_hi.yll + nmpt_hi.nrows * nmpt_hi.dy - 2.0
    else:
        hi_e0 = hi_n0 = hi_e1 = hi_n1 = 0.0

    log("3. Loading OSM attribute-only dictionary (with timestamps)...")
    osm_dict = load_osm_dictionary()
    log(f"   OSM dict: {len(osm_dict['roads'])} highway ways, {len(osm_dict['buildings'])} named buildings, {len(osm_dict['metro'])} metro stations")

    log("4. Extracting & ST_Intersection-clipping ALL BDOT10k Master Geometry layers to Mokotów...")
    bdot_buildings = load_bdot_clipped(zf, "OT_BUBD_A", mok_poly, prep_mok)
    bdot_roads = load_bdot_clipped(zf, "OT_SKJZ_L", mok_poly, prep_mok)
    bdot_trams = load_bdot_clipped(zf, "OT_SKTR_L", mok_poly, prep_mok)
    bdot_paths = load_bdot_clipped(zf, "OT_SKRP_L", mok_poly, prep_mok)
    bdot_ptkm = load_bdot_clipped(zf, "OT_PTKM_A", mok_poly, prep_mok)
    bdot_ptpl = load_bdot_clipped(zf, "OT_PTPL_A", mok_poly, prep_mok)
    bdot_stops = load_bdot_clipped(zf, "OT_OIKM_P", mok_poly, prep_mok)
    bdot_water = load_bdot_clipped(zf, "OT_PTWP_A", mok_poly, prep_mok)
    log(
        f"   Clipped BDOT10k: BUBD={len(bdot_buildings)}, SKJZ={len(bdot_roads)}, SKTR={len(bdot_trams)}, "
        f"SKRP={len(bdot_paths)}, PTKM={len(bdot_ptkm)}, PTPL={len(bdot_ptpl)}, OIKM={len(bdot_stops)}, PTWP={len(bdot_water)}"
    )

    # -----------------------------------------------------------------------
    # A. DISTRICT TERRAIN MESH (MASKED STRICTLY TO OT_ADMS_A MOKOTÓW!)
    # -----------------------------------------------------------------------
    log("5. Building Mokotów-masked 3D NMT terrain (capturing Warsaw Escarpment)...")
    t_cols, t_rows = 240, 176  # ~35m spacing for silky-smooth WebGL relief
    es_v = np.linspace(e_min, e_max, t_cols)
    ns_v = np.linspace(n_min, n_max, t_rows)
    t_pos = np.zeros((t_rows * t_cols, 3), dtype=np.float32)
    t_uv = np.zeros((t_rows * t_cols, 2), dtype=np.float32)
    t_elev = np.zeros((t_rows, t_cols), dtype=np.float32)
    t_in = np.zeros((t_rows, t_cols), dtype=bool)

    for r in range(t_rows):
        n_val = float(ns_v[r])
        v = r / (t_rows - 1)
        z_local = -(n_val - center_n)
        for c in range(t_cols):
            e_val = float(es_v[c])
            u = c / (t_cols - 1)
            idx = r * t_cols + c
            zv = nmt.sample(e_val, n_val)
            t_elev[r, c] = zv
            t_pos[idx] = (e_val - center_e, zv - Z_REF, z_local)
            t_uv[idx] = (u, v)
            t_in[r, c] = prep_mok.contains(Point(e_val, n_val))

    z_min_terr = float(t_elev[t_in].min())
    z_max_terr = float(t_elev[t_in].max())
    log(f"   Mokotów NMT range: {z_min_terr:.2f} .. {z_max_terr:.2f} m n.p.m. (Escarpment drop: {z_max_terr - z_min_terr:.1f} m!)")

    # Mask terrain triangles strictly to cells touching Mokotów polygon
    t_indices = []
    for r in range(t_rows - 1):
        for c in range(t_cols - 1):
            if t_in[r, c] or t_in[r, c + 1] or t_in[r + 1, c] or t_in[r + 1, c + 1]:
                a = r * t_cols + c
                b = a + 1
                d = (r + 1) * t_cols + c
                e = d + 1
                t_indices.extend([a, b, e, a, e, d])
    t_indices = np.array(t_indices, dtype=np.uint32)

    # 3D Administrative Border polyline (all 1,209 vertices of OT_ADMS_A Mokotów!)
    border_coords = list(mok_poly.exterior.coords)
    border_pos = np.array(
        [[e - center_e, nmt.sample(e, n) + 0.6 - Z_REF, -(n - center_n)] for e, n in border_coords],
        dtype=np.float32,
    )

    # CityGML 3.0 TINRelief (90m grid masked to Mokotów -> ~8,500 triangles inside district!)
    g_cols, g_rows = 95, 70
    es_g = np.linspace(e_min, e_max, g_cols)
    ns_g = np.linspace(n_min, n_max, g_rows)
    tin_tris_gml = []
    for r in range(g_rows - 1):
        for c in range(g_cols - 1):
            mc_e = 0.5 * (es_g[c] + es_g[c + 1])
            mc_n = 0.5 * (ns_g[r] + ns_g[r + 1])
            if not prep_mok.contains(Point(mc_e, mc_n)):
                continue
            p00 = (es_g[c], ns_g[r], nmt.sample(es_g[c], ns_g[r]))
            p10 = (es_g[c + 1], ns_g[r], nmt.sample(es_g[c + 1], ns_g[r]))
            p11 = (es_g[c + 1], ns_g[r + 1], nmt.sample(es_g[c + 1], ns_g[r + 1]))
            p01 = (es_g[c], ns_g[r + 1], nmt.sample(es_g[c], ns_g[r + 1]))
            tin_tris_gml.append((p00, p10, p11, p00))
            tin_tris_gml.append((p00, p11, p01, p00))

    # -----------------------------------------------------------------------
    # B. ALL ~13,400 BUILDINGS (OT_BUBD_A Master Geometry + GUGiK NMPT Heights)
    # -----------------------------------------------------------------------
    log("6. Processing ALL ~13,400 BDOT10k OT_BUBD_A Buildings (NMPT heights + osiedle + binary mesh)...")

    CAT_LIST = ["residential", "office", "commercial", "hospital", "education", "hotel", "industrial", "utility", "garage", "outbuilding"]
    CAT_TO_IDX = {c: i for i, c in enumerate(CAT_LIST)}
    CAT_CLASS = {
        "residential": "1000", "office": "1030", "commercial": "1020", "hospital": "1060",
        "education": "1070", "hotel": "1050", "industrial": "1040", "utility": "1090",
        "garage": "1080", "outbuilding": "1100",
    }

    def classify_bldg(fn):
        s = fn.lower()
        if "mieszkal" in s or "wielorodzin" in s or "jednorodzin" in s or "zamieszkania" in s:
            return "residential"
        if "biur" in s or "firm" in s or "urząd" in s:
            return "office"
        if "handlow" in s or "usług" in s or "centrum" in s:
            return "commercial"
        if "szpital" in s or "zdrow" in s or "przychodni" in s:
            return "hospital"
        if "oświat" in s or "szko" in s or "przedszkol" in s or "uczel" in s or "kultur" in s or "sport" in s:
            return "education"
        if "hotel" in s:
            return "hotel"
        if "przemysł" in s or "magazyn" in s or "produkcyj" in s:
            return "industrial"
        if "stacja" in s or "transformator" in s or "technicz" in s or "ciepłown" in s or "elektrown" in s:
            return "utility"
        if "gara" in s or "parking" in s:
            return "garage"
        return "outbuilding"

    def find_osiedle(pt):
        for o in osiedla:
            if o["prep"].contains(pt):
                return o["name"]
        return "Mokotów"

    bldg_records = []
    wall_verts_chunks = []
    wall_face_ids = []
    roof_verts_chunks = []
    roof_face_ids = []

    osm_bldg_tree = osm_dict["bldg_tree"]
    z_max_all = z_max_terr

    for bf in bdot_buildings:
        p = bf["props"]
        fn = p.get("przewazajacaFunkcjaBudynku") or p.get("funkcjaOgolnaBudynku") or "budynek"
        storeys = int(p.get("liczbaKondygnacji", 1)) if str(p.get("liczbaKondygnacji", "")).isdigit() else 1
        cat = classify_bldg(fn)
        cat_i = CAT_TO_IDX[cat]
        extra = p.get("informacjaDodatkowa", "")

        for poly in iter_polygons(bf["geom"], 4.0):
            ext_ccw = orient_ccw_ring(poly.exterior.coords)
            if len(ext_ccw) < 3:
                continue
            b_idx = len(bldg_records)
            c_pt = poly.centroid
            be0, bn0, be1, bn1 = poly.bounds

            # Real GUGiK NMT ground elevation (prefer 1m NMT inside high-res corridor)
            in_hi = (nmpt_hi is not None and hi_e0 <= be0 and be1 <= hi_e1 and hi_n0 <= bn0 and bn1 <= hi_n1)
            nmt_use = nmt_hi if in_hi else nmt
            zg_c = nmt_use.sample(c_pt.x, c_pt.y)
            zg_perim = [nmt_use.sample(e, n) for e, n in ext_ccw]
            z_ground = round(min(zg_perim), 2)

            # Optional OSM named building & explicit height lookup (attribute dictionary only)
            osm_name = ""
            osm_h_val = None
            if osm_bldg_tree is not None:
                for ci in osm_bldg_tree.query(c_pt):
                    ob = osm_dict["buildings"][int(ci)]
                    if ob["geom"].contains(c_pt):
                        osm_name = ob["tags"].get("name", "")
                        if ob["tags"].get("height"):
                            try:
                                osm_h_val = float(re.sub(r"[^0-9.]", "", ob["tags"]["height"]))
                            except ValueError:
                                pass
                        break

            # Function-specific storey height calibrated empirically from GUGiK 1m Mokotow NMPT
            fl_scale = {
                "office": 3.85, "hospital": 3.85, "education": 3.65, "commercial": 4.4,
                "industrial": 4.8, "hotel": 3.3, "residential": 3.15, "utility": 3.6,
                "garage": 3.4, "outbuilding": 3.1,
            }.get(cat, 3.2)
            h_est = round(max(2.8, storeys * fl_scale + (1.0 if storeys >= 3 else 0.6)), 2)

            if in_hi:
                sl_nmt = nmt_hi.sample_box_stats(be0, bn0, be1, bn1)
                sl_nmpt = nmpt_hi.sample_box_stats(be0, bn0, be1, bn1)
                ndsm_box = np.maximum(0.0, sl_nmpt - sl_nmt)
                h_p75 = float(np.percentile(ndsm_box, 75)) if ndsm_box.size > 0 else h_est
                if storeys == 1 and poly.area < 160.0 and h_p75 > 9.0:
                    height, h_src, h_status = h_est, "BDOT10k storeys (filtered canopy)", "estimated"
                else:
                    height, h_src, h_status = round(max(2.8, h_p75), 2), "GUGiK NMPT-NMT (LiDAR 1m)", "measured"
            elif osm_h_val and 2.5 <= osm_h_val <= 200.0:
                height, h_src, h_status = round(osm_h_val, 2), "OpenStreetMap measured height", "measured"
            else:
                height, h_src, h_status = h_est, "BDOT10k storeys (NMPT-calibrated)", "estimated"

            z_roof = round(zg_c + height, 2)
            if z_roof > z_max_all:
                z_max_all = z_roof

            osiedle_nm = find_osiedle(c_pt)
            disp_name = osm_name or extra or f"{fn.capitalize()} ({osiedle_nm})"

            # Build binary wall triangles (2 tris per edge)
            y0 = z_ground - Z_REF
            y1 = z_roof - Z_REF
            m = len(ext_ccw)
            w_arr = np.empty((m * 6, 3), dtype=np.float32)
            for i in range(m):
                e_a, n_a = ext_ccw[i]
                e_b, n_b = ext_ccw[(i + 1) % m]
                xa, za = e_a - center_e, -(n_a - center_n)
                xb, zb = e_b - center_e, -(n_b - center_n)
                k = i * 6
                w_arr[k]     = (xa, y0, za)
                w_arr[k + 1] = (xb, y0, zb)
                w_arr[k + 2] = (xb, y1, zb)
                w_arr[k + 3] = (xa, y0, za)
                w_arr[k + 4] = (xb, y1, zb)
                w_arr[k + 5] = (xa, y1, za)
            wall_verts_chunks.append(w_arr)
            wall_face_ids.append(np.full(m * 2, b_idx, dtype=np.uint32))

            # Build binary roof triangles (handles interior courtyards too!)
            r_tris_2d = triangulate_polygon_to_tris_2d(poly)
            if r_tris_2d:
                r_arr = np.empty((len(r_tris_2d) * 3, 3), dtype=np.float32)
                for ti, (pa, pb, pc) in enumerate(r_tris_2d):
                    k = ti * 3
                    # Upward +Y normal in (x=E, y=Z, z=-N)
                    r_arr[k]     = (pa[0] - center_e, y1, -(pa[1] - center_n))
                    r_arr[k + 1] = (pc[0] - center_e, y1, -(pc[1] - center_n))
                    r_arr[k + 2] = (pb[0] - center_e, y1, -(pb[1] - center_n))
                roof_verts_chunks.append(r_arr)
                roof_face_ids.append(np.full(len(r_tris_2d), b_idx, dtype=np.uint32))

            bldg_records.append({
                "id": f"BLDG_{b_idx+1:05d}",
                "name": disp_name,
                "cat_i": cat_i,
                "cat": cat,
                "fn": fn,
                "st": storeys,
                "h": round(z_roof - z_ground, 1),
                "zg": z_ground,
                "zr": z_roof,
                "h_src": h_src,
                "h_status": h_status,
                "area": round(poly.area, 1),
                "osiedle": osiedle_nm,
                "egib": p.get("identyfikatorEGiB", ""),
                "ver": p.get("wersja", ""),
                "ce": round(c_pt.x, 1),
                "cn": round(c_pt.y, 1),
                "ext": ext_ccw,
            })

    log(f"   Built {len(bldg_records)} BDOT10k buildings in {time.time() - t0:.1f}s")

    # -----------------------------------------------------------------------
    # C. OT_PTKM_A + OT_PTPL_A (Z + 0.03 m, preserving all interior holes!)
    # -----------------------------------------------------------------------
    log("7. Processing BDOT10k OT_PTKM_A (with interior holes) & OT_PTPL_A (Z + 0.03 m)...")
    ptkm_verts_chunks = []
    ptkm_records = []

    def add_ptkm_poly(poly, kind, name, mat, ver):
        tris_2d = triangulate_polygon_to_tris_2d(poly, densify_step=45.0)
        if not tris_2d:
            return
        arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
        for ti, (pa, pb, pc) in enumerate(tris_2d):
            k = ti * 3
            arr[k]     = (pa[0] - center_e, nmt.sample(pa[0], pa[1]) + Z_OFF_PTKM - Z_REF, -(pa[1] - center_n))
            arr[k + 1] = (pc[0] - center_e, nmt.sample(pc[0], pc[1]) + Z_OFF_PTKM - Z_REF, -(pc[1] - center_n))
            arr[k + 2] = (pb[0] - center_e, nmt.sample(pb[0], pb[1]) + Z_OFF_PTKM - Z_REF, -(pb[1] - center_n))
        ptkm_verts_chunks.append(arr)
        ptkm_records.append({
            "id": f"TRAN_SQ_{len(ptkm_records)+1:04d}",
            "kind": kind, "name": name, "mat": mat, "ver": ver, "poly": poly,
            "holes": len(poly.interiors),
        })

    for idx, f_km in enumerate(bdot_ptkm, start=1):
        for poly in iter_polygons(f_km["geom"], 5.0):
            add_ptkm_poly(poly, "transport_corridor", f"Teren komunikacyjny OT_PTKM_A #{idx}", "nawierzchnia drogowa", f_km["props"].get("wersja", ""))
    for idx, f_pl in enumerate(bdot_ptpl, start=1):
        for poly in iter_polygons(f_pl["geom"], 10.0):
            add_ptkm_poly(poly, "plaza", f"Plac utwardzony OT_PTPL_A #{idx}", f_pl["props"].get("materialNawierzchni", "masa bitumiczna"), f_pl["props"].get("wersja", ""))
    log(f"   OT_PTKM_A + OT_PTPL_A: {len(ptkm_records)} polygons")

    # -----------------------------------------------------------------------
    # D. ROADS (OT_SKJZ_L ONLY) + OSM TIMESTAMP MERGE + INTERSECTION TRIMMING (Z + 0.06 m)
    # -----------------------------------------------------------------------
    log("8. Processing ALL ~6,188 BDOT10k OT_SKJZ_L Roads + OSM Timestamp Merge + Junction Trimming (Z + 0.06 m)...")

    def fallback_w(klasa, lanes):
        if lanes and str(lanes).isdigit():
            return max(4.5, int(lanes) * 3.1)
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

    def road_class_code(klasa):
        k = klasa.lower()
        if "ekspresowa" in k or "przyśpieszonego" in k or "przyspieszonego" in k:
            return 0  # GP / S (arterial express)
        if "główna" in k:
            return 1  # G (primary)
        if "zbiorcza" in k:
            return 2  # Z (collector)
        if "lokalna" in k:
            return 3  # L (local)
        return 4      # D / W (access)

    raw_roads = []
    osm_enriched_cnt = 0
    osm_newer_cnt = 0
    bus_lane_cnt = 0

    for rf in bdot_roads:
        p = rf["props"]
        klasa = p.get("klasaDrogi", "droga wewnętrzna")
        ccode = road_class_code(klasa)
        for line in iter_lines(rf["geom"], 1.0):
            enr = enrich_road_from_osm(line, p, osm_dict)
            if enr["osm_applied"]:
                osm_enriched_cnt += 1
            if enr["osm_newer"]:
                osm_newer_cnt += 1
            if enr["bus_lanes"]:
                bus_lane_cnt += 1
            w = enr["width_bdot"] if enr["width_bdot"] else fallback_w(klasa, enr["lanes"])
            w = max(3.0, min(16.0, w))
            raw_roads.append({
                "line": line, "half_w": w / 2.0, "width_m": round(w, 1),
                "street": enr["street"], "klasa": klasa, "ccode": ccode,
                "material": enr["material"], "lanes": enr["lanes"],
                "bus_lanes": enr["bus_lanes"], "oneway": enr["oneway"],
                "maxspeed": enr["maxspeed"], "bdot_version": enr["bdot_version"],
                "osm_way_id": enr["osm_way_id"], "osm_timestamp": enr["osm_timestamp"],
                "osm_newer": enr["osm_newer"], "osm_applied": enr["osm_applied"],
            })

    trimmed_roads, intersections = build_trimmed_roads_and_intersections(raw_roads)
    log(
        f"   Roads: {len(raw_roads)} raw -> {len(trimmed_roads)} trimmed ribbons, {len(intersections)} tran:Intersection hubs | "
        f"OSM enriched: {osm_enriched_cnt} (newer: {osm_newer_cnt}, bus_lanes: {bus_lane_cnt})"
    )

    # Pack trimmed road ribbons into binary buffer
    road_verts_chunks = []
    road_face_ids = []
    road_face_ccodes = []
    road_meta_list = []

    for r_idx, seg in enumerate(trimmed_roads):
        L_pts, R_pts = seg["left"], seg["right"]
        n = min(len(L_pts), len(R_pts))
        if n < 2:
            continue
        arr = np.empty(((n - 1) * 6, 3), dtype=np.float32)
        for i in range(n - 1):
            l0, l1 = L_pts[i], L_pts[i + 1]
            r0, r1 = R_pts[i], R_pts[i + 1]
            vl0 = (l0[0] - center_e, nmt.sample(l0[0], l0[1]) + Z_OFF_ROAD - Z_REF, -(l0[1] - center_n))
            vl1 = (l1[0] - center_e, nmt.sample(l1[0], l1[1]) + Z_OFF_ROAD - Z_REF, -(l1[1] - center_n))
            vr0 = (r0[0] - center_e, nmt.sample(r0[0], r0[1]) + Z_OFF_ROAD - Z_REF, -(r0[1] - center_n))
            vr1 = (r1[0] - center_e, nmt.sample(r1[0], r1[1]) + Z_OFF_ROAD - Z_REF, -(r1[1] - center_n))
            k = i * 6
            arr[k]     = vl0; arr[k + 1] = vr0; arr[k + 2] = vr1
            arr[k + 3] = vl0; arr[k + 4] = vr1; arr[k + 5] = vl1
        road_verts_chunks.append(arr)
        ntris = (n - 1) * 2
        road_face_ids.append(np.full(ntris, len(road_meta_list), dtype=np.uint32))
        cc = 5 if seg["bus_lanes"] else seg["ccode"]  # code 5 highlights bus lanes in transport mode!
        road_face_ccodes.append(np.full(ntris, cc, dtype=np.uint8))
        road_meta_list.append({
            "id": f"TRAN_RD_{len(road_meta_list)+1:05d}",
            "name": seg["street"], "klasa": seg["klasa"], "cc": cc,
            "w": seg["width_m"], "mat": seg["material"],
            "lanes": seg["lanes"], "bus": seg["bus_lanes"], "oneway": seg["oneway"],
            "spd": seg["maxspeed"], "bver": seg["bdot_version"][:10],
            "oid": seg["osm_way_id"], "ots": seg["osm_timestamp"][:10],
            "onew": 1 if seg["osm_newer"] else 0, "oapp": seg["osm_applied"],
            "tr": f"{seg['trim_s']}/{seg['trim_e']}",
        })

    # Pack tran:Intersection aprons
    inter_verts_chunks = []
    inter_face_ids = []
    inter_meta_list = []
    for isec in intersections:
        tris_2d = triangulate_polygon_to_tris_2d(isec["poly"])
        if not tris_2d:
            continue
        arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
        for ti, (pa, pb, pc) in enumerate(tris_2d):
            k = ti * 3
            arr[k]     = (pa[0] - center_e, nmt.sample(pa[0], pa[1]) + Z_OFF_ROAD - Z_REF, -(pa[1] - center_n))
            arr[k + 1] = (pc[0] - center_e, nmt.sample(pc[0], pc[1]) + Z_OFF_ROAD - Z_REF, -(pc[1] - center_n))
            arr[k + 2] = (pb[0] - center_e, nmt.sample(pb[0], pb[1]) + Z_OFF_ROAD - Z_REF, -(pb[1] - center_n))
        inter_verts_chunks.append(arr)
        inter_face_ids.append(np.full(len(tris_2d), len(inter_meta_list), dtype=np.uint32))
        inter_meta_list.append({
            "id": isec["gml_id"], "name": isec["name"], "deg": isec["degree"],
            "ce": round(isec["center"][0], 1), "cn": round(isec["center"][1], 1),
        })

    # -----------------------------------------------------------------------
    # E. FOOTPATHS & CYCLEWAYS (OT_SKRP_L, Z + 0.045 m)
    # -----------------------------------------------------------------------
    log("9. Processing BDOT10k OT_SKRP_L Footpaths & Cycleways (Z + 0.045 m)...")
    foot_chunks, cycle_chunks = [], []
    aux_gml_records = []
    for idx, pf in enumerate(bdot_paths, start=1):
        p = pf["props"]
        rodzaj = p.get("rodzaj", "ciąg pieszy")
        is_c = "rower" in rodzaj.lower()
        hw = 1.15 if is_c else 0.9
        for ci, line in enumerate(iter_lines(pf["geom"], 1.5)):
            L_pts, R_pts, _ = polyline_to_ribbon_strips(line, hw, densify_step=30.0)
            n = min(len(L_pts), len(R_pts))
            if n < 2:
                continue
            arr = np.empty(((n - 1) * 6, 3), dtype=np.float32)
            for i in range(n - 1):
                l0, l1, r0, r1 = L_pts[i], L_pts[i + 1], R_pts[i], R_pts[i + 1]
                vl0 = (l0[0] - center_e, nmt.sample(l0[0], l0[1]) + Z_OFF_FOOTPATH - Z_REF, -(l0[1] - center_n))
                vl1 = (l1[0] - center_e, nmt.sample(l1[0], l1[1]) + Z_OFF_FOOTPATH - Z_REF, -(l1[1] - center_n))
                vr0 = (r0[0] - center_e, nmt.sample(r0[0], r0[1]) + Z_OFF_FOOTPATH - Z_REF, -(r0[1] - center_n))
                vr1 = (r1[0] - center_e, nmt.sample(r1[0], r1[1]) + Z_OFF_FOOTPATH - Z_REF, -(r1[1] - center_n))
                k = i * 6
                arr[k] = vl0; arr[k + 1] = vr0; arr[k + 2] = vr1
                arr[k + 3] = vl0; arr[k + 4] = vr1; arr[k + 5] = vl1
            (cycle_chunks if is_c else foot_chunks).append(arr)
            aux_gml_records.append({"id": f"TRAN_AUX_{idx:05d}_{ci}", "kind": "cycleway" if is_c else "footway", "L": L_pts, "R": R_pts})

    # -----------------------------------------------------------------------
    # F. TRAMWAYS & RAILWAYS (OT_SKTR_L ONLY, Z + 0.09 m / rails Z + 0.12 m)
    # -----------------------------------------------------------------------
    log("10. Processing BDOT10k OT_SKTR_L Tramways & Railways (Z + 0.09 m)...")
    tram_verts_chunks, tram_face_ids, rail_line_chunks = [], [], []
    tram_records = []
    for idx, tf in enumerate(bdot_trams, start=1):
        p = tf["props"]
        veh = p.get("rodzajPojazduSzynowego", "tramwaj")
        tracks = int(p.get("liczbaTorow", 2)) if str(p.get("liczbaTorow", "")).isdigit() else 1
        hw = 3.2 if tracks >= 2 else 1.8
        for ci, line in enumerate(iter_lines(tf["geom"], 1.0)):
            L_pts, R_pts, _ = polyline_to_ribbon_strips(line, hw, densify_step=18.0)
            n = min(len(L_pts), len(R_pts))
            if n < 2:
                continue
            arr = np.empty(((n - 1) * 6, 3), dtype=np.float32)
            for i in range(n - 1):
                l0, l1, r0, r1 = L_pts[i], L_pts[i + 1], R_pts[i], R_pts[i + 1]
                vl0 = (l0[0] - center_e, nmt.sample(l0[0], l0[1]) + Z_OFF_TRAM - Z_REF, -(l0[1] - center_n))
                vl1 = (l1[0] - center_e, nmt.sample(l1[0], l1[1]) + Z_OFF_TRAM - Z_REF, -(l1[1] - center_n))
                vr0 = (r0[0] - center_e, nmt.sample(r0[0], r0[1]) + Z_OFF_TRAM - Z_REF, -(r0[1] - center_n))
                vr1 = (r1[0] - center_e, nmt.sample(r1[0], r1[1]) + Z_OFF_TRAM - Z_REF, -(r1[1] - center_n))
                k = i * 6
                arr[k] = vl0; arr[k + 1] = vr0; arr[k + 2] = vr1
                arr[k + 3] = vl0; arr[k + 4] = vr1; arr[k + 5] = vl1
            tram_verts_chunks.append(arr)
            tram_face_ids.append(np.full((n - 1) * 2, len(tram_records), dtype=np.uint32))

            # Steel rails line segments
            rail_offs = [1.8, 0.4, -0.4, -1.8] if tracks >= 2 else [0.72, -0.72]
            for ro in rail_offs:
                rl, rr, _ = polyline_to_ribbon_strips(line, abs(ro), densify_step=18.0)
                strip = rl if ro > 0 else rr
                if len(strip) >= 2:
                    segs = np.empty(((len(strip) - 1) * 2, 3), dtype=np.float32)
                    for i in range(len(strip) - 1):
                        a, b = strip[i], strip[i + 1]
                        segs[i * 2]     = (a[0] - center_e, nmt.sample(a[0], a[1]) + Z_OFF_TRAM_RAIL - Z_REF, -(a[1] - center_n))
                        segs[i * 2 + 1] = (b[0] - center_e, nmt.sample(b[0], b[1]) + Z_OFF_TRAM_RAIL - Z_REF, -(b[1] - center_n))
                    rail_line_chunks.append(segs)

            tram_records.append({
                "id": f"TRAN_RAIL_{len(tram_records)+1:04d}",
                "name": f"{'Linia tramwajowa' if 'tram' in veh.lower() else 'Linia kolejowa'} (BDOT10k OT_SKTR_L)",
                "veh": veh, "tracks": tracks, "trac": p.get("rodzajTrakcji", "zelektryfikowana"),
                "ver": p.get("wersja", "")[:10], "L": L_pts, "R": R_pts,
            })

    # -----------------------------------------------------------------------
    # G. WATERBODIES (OT_PTWP_A) & TRANSIT STOPS (OT_OIKM_P + Metro M1)
    # -----------------------------------------------------------------------
    log("11. Processing WaterBodies (Wisła, Jeziorko Czerniakowskie...) & Transit Stops...")
    water_verts_chunks, water_face_ids, water_records = [], [], []
    for idx, wf in enumerate(bdot_water, start=1):
        p = wf["props"]
        for poly in iter_polygons(wf["geom"], 25.0):
            tris_2d = triangulate_polygon_to_tris_2d(poly, densify_step=40.0)
            if not tris_2d:
                continue
            zs = [nmt.sample(e, n) for e, n in list(poly.exterior.coords)[::max(1, len(poly.exterior.coords)//20)]]
            z_w = round(float(np.percentile(zs, 25)) + 0.12, 2)
            arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
            for ti, (pa, pb, pc) in enumerate(tris_2d):
                k = ti * 3
                arr[k]     = (pa[0] - center_e, z_w - Z_REF, -(pa[1] - center_n))
                arr[k + 1] = (pc[0] - center_e, z_w - Z_REF, -(pc[1] - center_n))
                arr[k + 2] = (pb[0] - center_e, z_w - Z_REF, -(pb[1] - center_n))
            water_verts_chunks.append(arr)
            water_face_ids.append(np.full(len(tris_2d), len(water_records), dtype=np.uint32))
            water_records.append({
                "id": f"WTR_{len(water_records)+1:03d}",
                "name": p.get("nazwa") or p.get("rodzaj", "Woda powierzchniowa"),
                "kind": p.get("rodzaj", "woda stojąca"),
                "zw": z_w, "poly": poly,
            })

    stops_records = []
    for idx, st in enumerate(bdot_stops, start=1):
        if not isinstance(st["geom"], Point):
            continue
        e, n = st["geom"].x, st["geom"].y
        z = round(nmt.sample(e, n), 2)
        p = st["props"]
        stops_records.append({
            "id": f"FRN_STOP_{idx:04d}",
            "name": p.get("nazwa", f"Przystanek #{idx}"),
            "kind": p.get("rodzaj", "przystanek"),
            "pos": [round(e - center_e, 2), round(z - Z_REF, 2), round(-(n - center_n), 2)],
            "e": round(e, 1), "n": round(n, 1), "z": z,
        })

    metro_records = []
    for idx, mt in enumerate(osm_dict["metro"], start=1):
        pt = Point(mt["e"], mt["n"])
        if not prep_mok.contains(pt):
            continue
        z = round(nmt.sample(mt["e"], mt["n"]), 2)
        metro_records.append({
            "id": f"FRN_METRO_{idx:02d}",
            "name": f"Metro {mt['name']}",
            "pos": [round(mt["e"] - center_e, 2), round(z - Z_REF, 2), round(-(mt["n"] - center_n), 2)],
            "e": round(mt["e"], 1), "n": round(mt["n"], 1), "z": z,
        })

    # -----------------------------------------------------------------------
    # H. WRITE FULL-DISTRICT OGC CITYGML 3.0 XML FILE
    # -----------------------------------------------------------------------
    gml_path = os.path.join(OUT_DIR, "warszawa_mokotow_citygml3.gml")
    log(f"12. Writing FULL-DISTRICT OGC CityGML 3.0 file -> {gml_path} ...")
    with open(gml_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(
            '<core:CityModel gml:id="Warszawa_Mokotow_FullDistrict_CityGML3"\n'
            '  xmlns:core="http://www.opengis.net/citygml/3.0"\n'
            '  xmlns:bldg="http://www.opengis.net/citygml/building/3.0"\n'
            '  xmlns:con="http://www.opengis.net/citygml/construction/3.0"\n'
            '  xmlns:tran="http://www.opengis.net/citygml/transportation/3.0"\n'
            '  xmlns:dem="http://www.opengis.net/citygml/relief/3.0"\n'
            '  xmlns:wtr="http://www.opengis.net/citygml/waterbody/3.0"\n'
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
            '    http://www.opengis.net/citygml/waterbody/3.0 https://schemas.opengis.net/citygml/waterbody/3.0/waterBody.xsd\n'
            '    http://www.opengis.net/citygml/cityfurniture/3.0 https://schemas.opengis.net/citygml/cityfurniture/3.0/cityFurniture.xsd\n'
            '    http://www.opengis.net/citygml/generics/3.0 https://schemas.opengis.net/citygml/generics/3.0/generics.xsd">\n'
        )
        f.write("  <gml:description>Pełny model 3D OGC CityGML 3.0 dzielnicy Mokotów (Warszawa, 35.39 km2) w granicach OT_ADMS_A. Geometria referencyjna: BDOT10k (zabudowa i ciągi komunikacyjne), wysokości: GUGiK NMT/NMPT PL-EVRF2007-NH, słownik atrybutów: OSM (out meta).</gml:description>\n")
        f.write("  <gml:name>Dzielnica Mokotów (OT_ADMS_A) — CityGML 3.0</gml:name>\n")
        f.write(f'  <gml:boundedBy><gml:Envelope srsName="{SRS_NAME}" srsDimension="3"><gml:lowerCorner>{e_min:.2f} {n_min:.2f} {z_min_terr:.2f}</gml:lowerCorner><gml:upperCorner>{e_max:.2f} {n_max:.2f} {z_max_all:.2f}</gml:upperCorner></gml:Envelope></gml:boundedBy>\n')
        f.write(f"  <core:creationDate>{CREATION_DATE}</core:creationDate>\n")

        # 1. ReliefFeature (TIN clipped to Mokotów OT_ADMS_A)
        f.write('  <core:cityObjectMember><dem:ReliefFeature gml:id="RELIEF_NMT_MOKOTOW_FULL">\n')
        f.write("    <gml:name>NMT Dzielnicy Mokotów (GUGiK PL-EVRF2007-NH)</gml:name>\n")
        f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
        f.write("    <dem:lod>1</dem:lod>\n")
        f.write('    <dem:reliefComponent><dem:TINRelief gml:id="TIN_MOKOTOW_FULL"><dem:lod>1</dem:lod><dem:tin>\n')
        f.write(f'      <gml:TriangulatedSurface gml:id="TIN_SURF_MOKOTOW" srsName="{SRS_NAME}" srsDimension="3"><gml:patches>\n')
        for tri in tin_tris_gml:
            f.write(f"        <gml:Triangle><gml:exterior><gml:LinearRing><gml:posList>{fmt_pos3(tri)}</gml:posList></gml:LinearRing></gml:exterior></gml:Triangle>\n")
        f.write("      </gml:patches></gml:TriangulatedSurface></dem:tin></dem:TINRelief></dem:reliefComponent>\n")
        f.write("  </dem:ReliefFeature></core:cityObjectMember>\n")

        # 2. ALL ~13,400 Buildings (compact strict CityGML 3.0: GroundSurface, WallSurface, RoofSurface + lod1Solid + con:height)
        for b in bldg_records:
            bid = b["id"]
            ext = b["ext"]
            z0, z1 = b["zg"], b["zr"]
            g_ring = [(e, n, z0) for e, n in reversed(ext)]
            r_ring = [(e, n, z1) for e, n in ext]
            m = len(ext)
            f.write(f'  <core:cityObjectMember><bldg:Building gml:id="{bid}">\n')
            f.write(f"    <gml:name>{xml_esc(b['name'])}</gml:name>\n")
            f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            write_gen_attrs(f, {"osiedle": b["osiedle"], "egib_id": b["egib"], "height_source": b["h_src"]}, "    ")
            # Boundary surfaces (Ground, Wall, Roof)
            f.write(f'    <core:boundary><con:GroundSurface gml:id="{bid}_g"><core:lod2MultiSurface><gml:MultiSurface gml:id="{bid}_gms" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>\n')
            write_poly_xml(f, f"{bid}_gp", g_ring, None, "      ")
            f.write("    </gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface></con:GroundSurface></core:boundary>\n")

            f.write(f'    <core:boundary><con:WallSurface gml:id="{bid}_w"><core:lod2MultiSurface><gml:MultiSurface gml:id="{bid}_wms" srsName="{SRS_NAME}" srsDimension="3">\n')
            for wi in range(m):
                e0_, n0_ = ext[wi]
                e1_, n1_ = ext[(wi + 1) % m]
                f.write("      <gml:surfaceMember>")
                write_poly_xml(f, f"{bid}_w{wi}", [(e0_, n0_, z0), (e1_, n1_, z0), (e1_, n1_, z1), (e0_, n0_, z1)], None, "")
                f.write("      </gml:surfaceMember>\n")
            f.write("    </gml:MultiSurface></core:lod2MultiSurface></con:WallSurface></core:boundary>\n")

            f.write(f'    <core:boundary><con:RoofSurface gml:id="{bid}_r"><core:lod2MultiSurface><gml:MultiSurface gml:id="{bid}_rms" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>\n')
            write_poly_xml(f, f"{bid}_rp", r_ring, None, "      ")
            f.write("    </gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface></con:RoofSurface></core:boundary>\n")

            # lod1Solid referencing boundary polygons via xlink:href
            f.write(f'    <core:lod1Solid><gml:Solid gml:id="{bid}_s1" srsName="{SRS_NAME}" srsDimension="3"><gml:exterior><gml:Shell gml:id="{bid}_sh1">')
            f.write(f'<gml:surfaceMember xlink:href="#{bid}_gp"/><gml:surfaceMember xlink:href="#{bid}_rp"/>')
            for wi in range(m):
                f.write(f'<gml:surfaceMember xlink:href="#{bid}_w{wi}"/>')
            f.write("</gml:Shell></gml:exterior></gml:Solid></core:lod1Solid>\n")

            f.write(f'    <con:height><con:Height><con:highReference>highestRoofEdge</con:highReference><con:lowReference>lowestGroundPoint</con:lowReference><con:status>{b["h_status"]}</con:status><con:value uom="m">{b["h"]:.1f}</con:value></con:Height></con:height>\n')
            f.write(f"    <bldg:class>{CAT_CLASS[b['cat']]}</bldg:class>\n")
            f.write(f"    <bldg:function>{xml_esc(b['fn'])}</bldg:function>\n")
            f.write(f"    <bldg:storeysAboveGround>{b['st']}</bldg:storeysAboveGround>\n")
            f.write("  </bldg:Building></core:cityObjectMember>\n")

        # 3. Roads grouped by street (BDOT10k OT_SKJZ_L Master Geometry + tran:Intersection!)
        roads_by_st = collections.defaultdict(list)
        for seg in trimmed_roads:
            roads_by_st[seg["street"]].append(seg)

        for r_i, (st_name, secs) in enumerate(roads_by_st.items(), start=1):
            rid = f"TRAN_ROAD_{r_i:04d}"
            f.write(f'  <core:cityObjectMember><tran:Road gml:id="{rid}">\n')
            f.write(f"    <gml:name>{xml_esc(st_name)}</gml:name>\n")
            f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            write_gen_attrs(f, {
                "geometry_master": "BDOT10k OT_SKJZ_L",
                "z_offset_m": Z_OFF_ROAD,
                "lanes": secs[0]["lanes"],
                "bus_lanes": secs[0]["bus_lanes"],
                "maxspeed": secs[0]["maxspeed"],
                "osm_timestamp": secs[0]["osm_timestamp"],
            }, "    ")
            f.write(f"    <tran:class>{xml_esc(secs[0]['klasa'])}</tran:class>\n")
            f.write("    <tran:function>road</tran:function>\n")
            for s_i, sec in enumerate(secs, start=1):
                sid = f"{rid}_S{s_i}"
                ring2 = sec["left"] + list(reversed(sec["right"]))
                ring3 = [(e, n, round(nmt.sample(e, n) + Z_OFF_ROAD, 1)) for e, n in ring2]
                f.write(f'    <tran:section><tran:Section gml:id="{sid}"><tran:trafficSpace><tran:TrafficSpace gml:id="{sid}_TS"><core:boundary><tran:TrafficArea gml:id="{sid}_TA"><core:lod2MultiSurface><gml:MultiSurface gml:id="{sid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
                write_poly_xml(f, f"{sid}_P", ring3, None, "")
                f.write(f'</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><tran:function>drivingLane</tran:function><tran:surfaceMaterial>{xml_esc(sec["material"])}</tran:surfaceMaterial></tran:TrafficArea></core:boundary><tran:function>drivingLane</tran:function><tran:granularity>way</tran:granularity><tran:trafficDirection>{"forwards" if sec["oneway"]=="yes" else "both"}</tran:trafficDirection></tran:TrafficSpace></tran:trafficSpace></tran:Section></tran:section>\n')
            if r_i == 1:
                for isec in intersections:
                    iid = isec["gml_id"]
                    ext = orient_ccw_ring(isec["poly"].exterior.coords)
                    if len(ext) < 3:
                        continue
                    r3 = [(e, n, round(nmt.sample(e, n) + Z_OFF_ROAD, 1)) for e, n in ext]
                    f.write(f'    <tran:intersection><tran:Intersection gml:id="{iid}"><gml:name>{xml_esc(isec["name"])}</gml:name><tran:trafficSpace><tran:TrafficSpace gml:id="{iid}_TS"><core:boundary><tran:TrafficArea gml:id="{iid}_TA"><core:lod2MultiSurface><gml:MultiSurface gml:id="{iid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
                    write_poly_xml(f, f"{iid}_P", r3, None, "")
                    f.write('</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><tran:function>roadIntersection</tran:function></tran:TrafficArea></core:boundary><tran:function>roadIntersection</tran:function></tran:TrafficSpace></tran:trafficSpace><tran:class>intersection</tran:class></tran:Intersection></tran:intersection>\n')
            f.write("  </tran:Road></core:cityObjectMember>\n")

        # 4. Tramways & Railways (BDOT10k OT_SKTR_L, Z + 0.09 m)
        if tram_records:
            f.write('  <core:cityObjectMember><tran:Railway gml:id="TRAN_RAILWAY_MOKOTOW_BDOT">\n')
            f.write("    <gml:name>Sieć tramwajowa i kolejowa Mokotowa (BDOT10k OT_SKTR_L)</gml:name>\n")
            f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            write_gen_attrs(f, {"geometry_master": "BDOT10k OT_SKTR_L", "z_offset_m": Z_OFF_TRAM}, "    ")
            for tr in tram_records:
                tid = tr["id"]
                ring2 = tr["L"] + list(reversed(tr["R"]))
                ring3 = [(e, n, round(nmt.sample(e, n) + Z_OFF_TRAM, 1)) for e, n in ring2]
                f.write(f'    <tran:trafficSpace><tran:TrafficSpace gml:id="{tid}_TS"><core:boundary><tran:TrafficArea gml:id="{tid}_TA"><core:lod2MultiSurface><gml:MultiSurface gml:id="{tid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
                write_poly_xml(f, f"{tid}_P", ring3, None, "")
                f.write('</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><tran:function>railTrack</tran:function></tran:TrafficArea></core:boundary><tran:function>railTrack</tran:function><tran:granularity>way</tran:granularity></tran:TrafficSpace></tran:trafficSpace>\n')
            f.write("    <tran:class>tramAndRail</tran:class>\n")
            f.write("  </tran:Railway></core:cityObjectMember>\n")

        # 5. Transport Areas & Plazas (OT_PTKM_A + OT_PTPL_A, Z + 0.03 m)
        for sq in ptkm_records:
            sid = sq["id"]
            ext = orient_ccw_ring(sq["poly"].exterior.coords)
            if len(ext) < 3:
                continue
            ext3 = [(e, n, round(nmt.sample(e, n) + Z_OFF_PTKM, 1)) for e, n in ext]
            holes3 = [
                [(e, n, round(nmt.sample(e, n) + Z_OFF_PTKM, 1)) for e, n in reversed(orient_ccw_ring(h.coords))]
                for h in sq["poly"].interiors if len(orient_ccw_ring(h.coords)) >= 3
            ]
            f.write(f'  <core:cityObjectMember><tran:Square gml:id="{sid}"><gml:name>{xml_esc(sq["name"])}</gml:name><core:creationDate>{CREATION_DATE}</core:creationDate><tran:auxiliaryTrafficSpace><tran:AuxiliaryTrafficSpace gml:id="{sid}_ATS"><core:boundary><tran:AuxiliaryTrafficArea gml:id="{sid}_ATA"><core:lod2MultiSurface><gml:MultiSurface gml:id="{sid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
            write_poly_xml(f, f"{sid}_P", ext3, holes3, "")
            f.write(f'</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><tran:function>{sq["kind"]}</tran:function></tran:AuxiliaryTrafficArea></core:boundary><tran:function>{sq["kind"]}</tran:function></tran:AuxiliaryTrafficSpace></tran:auxiliaryTrafficSpace><tran:class>{sq["kind"]}</tran:class></tran:Square></core:cityObjectMember>\n')

        # 6. WaterBodies (Wisła, Jeziorko Czerniakowskie, Staw Służewiecki...)
        for wb in water_records:
            wid = wb["id"]
            ext = orient_ccw_ring(wb["poly"].exterior.coords)
            if len(ext) < 3:
                continue
            ext3 = [(e, n, wb["zw"]) for e, n in ext]
            f.write(f'  <core:cityObjectMember><wtr:WaterBody gml:id="{wid}"><gml:name>{xml_esc(wb["name"])}</gml:name><core:creationDate>{CREATION_DATE}</core:creationDate><core:lod2MultiSurface><gml:MultiSurface gml:id="{wid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
            write_poly_xml(f, f"{wid}_P", ext3, None, "")
            f.write(f'</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><wtr:class>{xml_esc(wb["kind"])}</wtr:class></wtr:WaterBody></core:cityObjectMember>\n')

        # 7. Transit Stops & Metro M1 (frn:CityFurniture)
        for st in stops_records:
            f.write(f'  <core:cityObjectMember><frn:CityFurniture gml:id="{st["id"]}"><gml:name>{xml_esc(st["name"])}</gml:name><core:creationDate>{CREATION_DATE}</core:creationDate><core:lod0Point><gml:Point gml:id="{st["id"]}_PT" srsName="{SRS_NAME}" srsDimension="3"><gml:pos>{st["e"]:.1f} {st["n"]:.1f} {st["z"]:.1f}</gml:pos></gml:Point></core:lod0Point><frn:class>transit_stop</frn:class><frn:function>{xml_esc(st["kind"])}</frn:function></frn:CityFurniture></core:cityObjectMember>\n')
        for mt in metro_records:
            f.write(f'  <core:cityObjectMember><frn:CityFurniture gml:id="{mt["id"]}"><gml:name>{xml_esc(mt["name"])}</gml:name><core:creationDate>{CREATION_DATE}</core:creationDate><core:lod0Point><gml:Point gml:id="{mt["id"]}_PT" srsName="{SRS_NAME}" srsDimension="3"><gml:pos>{mt["e"]:.1f} {mt["n"]:.1f} {mt["z"]:.1f}</gml:pos></gml:Point></core:lod0Point><frn:class>metro_station</frn:class><frn:function>stacja metra M1</frn:function></frn:CityFurniture></core:cityObjectMember>\n')

        f.write("</core:CityModel>\n")

    gml_size_mb = os.path.getsize(gml_path) / (1024 * 1024)
    log(f"   Saved FULL Mokotów CityGML 3.0: {gml_size_mb:.2f} MB")

    # -----------------------------------------------------------------------
    # I. PACK BINARY WEBGL MESH + COMPACT METADATA JSON FOR 60 FPS VIEWER
    # -----------------------------------------------------------------------
    log("13. Packing binary WebGL meshes (viewer/mokotow_mesh.bin + mokotow_meta.json)...")
    shutil.copyfile(os.path.join(EXT_DIR, "ortho_mokotow_full.jpg"), os.path.join(VIEWER_DIR, "ortho_mokotow_full.jpg"))

    packer = BinaryPacker()
    packer.add_array("terrain_pos", t_pos)
    packer.add_array("terrain_uv", t_uv)
    packer.add_array("terrain_idx", t_indices)
    packer.add_array("border_pos", border_pos)

    bldg_wall_pos = np.concatenate(wall_verts_chunks, axis=0)
    bldg_wall_ids = np.concatenate(wall_face_ids, axis=0)
    bldg_roof_pos = np.concatenate(roof_verts_chunks, axis=0)
    bldg_roof_ids = np.concatenate(roof_face_ids, axis=0)
    packer.add_array("bldg_wall_pos", bldg_wall_pos)
    packer.add_array("bldg_wall_ids", bldg_wall_ids)
    packer.add_array("bldg_roof_pos", bldg_roof_pos)
    packer.add_array("bldg_roof_ids", bldg_roof_ids)

    ptkm_pos = np.concatenate(ptkm_verts_chunks, axis=0) if ptkm_verts_chunks else np.zeros((0, 3), dtype=np.float32)
    packer.add_array("ptkm_pos", ptkm_pos)

    foot_pos = np.concatenate(foot_chunks, axis=0) if foot_chunks else np.zeros((0, 3), dtype=np.float32)
    cycle_pos = np.concatenate(cycle_chunks, axis=0) if cycle_chunks else np.zeros((0, 3), dtype=np.float32)
    packer.add_array("foot_pos", foot_pos)
    packer.add_array("cycle_pos", cycle_pos)

    road_pos = np.concatenate(road_verts_chunks, axis=0) if road_verts_chunks else np.zeros((0, 3), dtype=np.float32)
    road_ids = np.concatenate(road_face_ids, axis=0) if road_face_ids else np.zeros((0,), dtype=np.uint32)
    road_cc = np.concatenate(road_face_ccodes, axis=0) if road_face_ccodes else np.zeros((0,), dtype=np.uint8)
    packer.add_array("road_pos", road_pos)
    packer.add_array("road_ids", road_ids)
    packer.add_array("road_cc", road_cc)

    inter_pos = np.concatenate(inter_verts_chunks, axis=0) if inter_verts_chunks else np.zeros((0, 3), dtype=np.float32)
    inter_ids = np.concatenate(inter_face_ids, axis=0) if inter_face_ids else np.zeros((0,), dtype=np.uint32)
    packer.add_array("inter_pos", inter_pos)
    packer.add_array("inter_ids", inter_ids)

    tram_pos = np.concatenate(tram_verts_chunks, axis=0) if tram_verts_chunks else np.zeros((0, 3), dtype=np.float32)
    tram_ids = np.concatenate(tram_face_ids, axis=0) if tram_face_ids else np.zeros((0,), dtype=np.uint32)
    rail_pos = np.concatenate(rail_line_chunks, axis=0) if rail_line_chunks else np.zeros((0, 3), dtype=np.float32)
    packer.add_array("tram_pos", tram_pos)
    packer.add_array("tram_ids", tram_ids)
    packer.add_array("rail_pos", rail_pos)

    water_pos = np.concatenate(water_verts_chunks, axis=0) if water_verts_chunks else np.zeros((0, 3), dtype=np.float32)
    water_ids = np.concatenate(water_face_ids, axis=0) if water_face_ids else np.zeros((0,), dtype=np.uint32)
    packer.add_array("water_pos", water_pos)
    packer.add_array("water_ids", water_ids)

    bin_path = os.path.join(VIEWER_DIR, "mokotow_mesh.bin")
    bin_bytes = packer.write(bin_path)

    # Compact per-building metadata arrays (super small JSON!)
    # Format per building: [id, name, cat_i, fn, storeys, height, z_ground, z_roof, h_src, area, osiedle, egib, ce, cn]
    bldg_compact = [
        [b["id"], b["name"], b["cat_i"], b["fn"], b["st"], b["h"], b["zg"], b["zr"], b["h_src"], b["area"], b["osiedle"], b["egib"], b["ce"], b["cn"]]
        for b in bldg_records
    ]
    road_compact = [
        [r["id"], r["name"], r["klasa"], r["cc"], r["w"], r["mat"], r["lanes"], r["bus"], r["oneway"], r["spd"], r["bver"], r["oid"], r["ots"], r["onew"], r["oapp"], r["tr"]]
        for r in road_meta_list
    ]
    inter_compact = [[i["id"], i["name"], i["deg"], i["ce"], i["cn"]] for i in inter_meta_list]
    tram_compact = [[t["id"], t["name"], t["veh"], t["tracks"], t["trac"], t["ver"]] for t in tram_records]
    water_compact = [[w["id"], w["name"], w["kind"], w["zw"]] for w in water_records]

    # Osiedla camera focus targets
    osiedla_cams = [
        {
            "name": o["name"],
            "x": round(o["center"][0] - center_e, 1),
            "z": round(-(o["center"][1] - center_n), 1),
            "e": o["center"][0],
            "n": o["center"][1],
        }
        for o in sorted(osiedla, key=lambda x: x["name"])
    ]

    meta_out = {
        "meta": {
            "title": "Dzielnica Mokotów (OT_ADMS_A) — Model 3D CityGML 3.0",
            "crs": SRS_NAME,
            "adms_unit": mok_meta,
            "width_m": round(width_m, 1),
            "height_m": round(height_m, 1),
            "center_e": round(center_e, 2),
            "center_n": round(center_n, 2),
            "z_ref": Z_REF,
            "z_min_terrain": round(z_min_terr, 2),
            "z_max_terrain": round(z_max_terr, 2),
            "z_max_scene": round(z_max_all, 2),
            "gml_size_mb": round(gml_size_mb, 2),
            "bin_size_mb": round(bin_bytes / (1024 * 1024), 2),
            "categories": CAT_LIST,
            "z_hierarchy": {
                "terrain_nmt": Z_OFF_TERRAIN,
                "ptkm_plazas": Z_OFF_PTKM,
                "footpaths": Z_OFF_FOOTPATH,
                "roads_intersections": Z_OFF_ROAD,
                "tramways": Z_OFF_TRAM,
            },
            "counts": {
                "buildings": len(bldg_records),
                "streets": len(roads_by_st),
                "road_segments": len(road_meta_list),
                "intersections": len(inter_meta_list),
                "foot_cycle_paths": len(aux_gml_records),
                "tram_rail_segments": len(tram_records),
                "ptkm_plazas": len(ptkm_records),
                "waterbodies": len(water_records),
                "transit_stops": len(stops_records),
                "metro_stations": len(metro_records),
                "tin_triangles_gml": len(tin_tris_gml),
                "osm_enriched_roads": osm_enriched_cnt,
                "osm_newer_roads": osm_newer_cnt,
                "bus_lane_segments": bus_lane_cnt,
            },
        },
        "toc": packer.toc,
        "osiedla": osiedla_cams,
        "buildings": bldg_compact,
        "roads": road_compact,
        "intersections": inter_compact,
        "trams": tram_compact,
        "water": water_compact,
        "stops": stops_records,
        "metro": metro_records,
    }
    meta_path = os.path.join(VIEWER_DIR, "mokotow_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_out, f, ensure_ascii=False, separators=(",", ":"))

    log(f"   Saved mokotow_mesh.bin ({bin_bytes/(1024*1024):.2f} MB) + mokotow_meta.json ({os.path.getsize(meta_path)/(1024*1024):.2f} MB)")
    log(f"=== FULL MOKOTOW DISTRICT BUILD DONE in {time.time() - t0:.1f}s ===")
    log("Summary: " + json.dumps(meta_out["meta"]["counts"], indent=2))


if __name__ == "__main__":
    main()
