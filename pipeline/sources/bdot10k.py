"""BDOT10k (PL.PZGiK.330.1465) Master Geometry data source loader clipped to OT_ADMS_A Mokotow."""
import math
import xml.etree.ElementTree as ET
import zipfile

from shapely.geometry import LineString, Point, Polygon
from shapely.prepared import prep

from pipeline.config import BDOT_ZIP, GML_NS, NS
from pipeline.geo_utils import parse_poslist


class BDOT10kSource:
    def __init__(self, zip_path=BDOT_ZIP):
        self.zf = zipfile.ZipFile(zip_path)
        self.mokotow_poly, self.mokotow_meta, self.osiedla = self._load_mokotow_adms()
        self.prep_mokotow = prep(self.mokotow_poly)

    def _load_mokotow_adms(self):
        root = ET.fromstring(self.zf.read("PL.PZGiK.330.1465/BDOT10k/PL.PZGiK.330.1465__OT_ADMS_A.xml"))
        mok_poly, mok_meta = None, None
        others = []
        for fm in root.findall("gml:featureMember", NS):
            f = list(fm)[0]
            nm = f.findtext("ot:nazwa", "", NS)
            pl = f.find(".//gml:exterior//gml:posList", NS)
            if pl is None or not pl.text:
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
                others.append((nm, poly))

        if mok_poly is None:
            raise RuntimeError("Mokotów polygon not found in BDOT10k OT_ADMS_A")

        osiedla = []
        for nm, p in others:
            if p.intersects(mok_poly) and p.intersection(mok_poly).area > 0.4 * p.area:
                cl = p.intersection(mok_poly)
                c = cl.centroid
                osiedla.append({"name": nm, "poly": cl, "prep": prep(cl), "center": (round(c.x, 1), round(c.y, 1))})
        osiedla.sort(key=lambda x: x["poly"].area)
        return mok_poly, mok_meta, osiedla

    def find_osiedle(self, pt):
        for o in self.osiedla:
            if o["prep"].contains(pt):
                return o["name"]
        return "Mokotów"

    def load_layer(self, layer_code):
        """Load and ST_Intersection-clip a BDOT10k XML layer to OT_ADMS_A['Mokotów']."""
        fname = f"PL.PZGiK.330.1465/BDOT10k/PL.PZGiK.330.1465__{layer_code}.xml"
        if fname not in self.zf.namelist():
            return []
        e0, n0, e1, n1 = self.mokotow_poly.bounds
        root = ET.fromstring(self.zf.read(fname))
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
            if not self.prep_mokotow.intersects(geom):
                continue
            if self.prep_mokotow.contains(geom):
                clipped = geom
            else:
                try:
                    clipped = geom.intersection(self.mokotow_poly)
                except Exception:
                    clipped = geom.buffer(0).intersection(self.mokotow_poly)
            if clipped.is_empty:
                continue
            features.append({"id": gid, "geom": clipped, "props": props})
        return features
