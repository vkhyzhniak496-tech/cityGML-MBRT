"""bldg:Building layer builder (BDOT10k OT_BUBD_A Master Geometry + GUGiK NMPT/NMT + OSM names)."""
import re
import numpy as np

from pipeline.config import Z_REF
from pipeline.geo_utils import iter_polygons, orient_ccw_ring, triangulate_polygon_to_tris_2d

CAT_LIST = ["residential", "office", "commercial", "hospital", "education", "hotel", "industrial", "utility", "garage", "outbuilding"]
CAT_TO_IDX = {c: i for i, c in enumerate(CAT_LIST)}
CAT_CLASS = {
    "residential": "1000", "office": "1030", "commercial": "1020", "hospital": "1060",
    "education": "1070", "hotel": "1050", "industrial": "1040", "utility": "1090",
    "garage": "1080", "outbuilding": "1100",
}
FLOOR_SCALE = {
    "office": 3.85, "hospital": 3.85, "education": 3.65, "commercial": 4.4,
    "industrial": 4.8, "hotel": 3.3, "residential": 3.15, "utility": 3.6,
    "garage": 3.4, "outbuilding": 3.1,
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


def build_buildings_layer(bdot, dem, osm, center_e, center_n):
    bdot_buildings = bdot.load_layer("OT_BUBD_A")
    records = []
    wall_chunks, wall_ids = [], []
    roof_chunks, roof_ids = [], []
    z_max_all = 0.0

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
            b_idx = len(records)
            c_pt = poly.centroid
            be0, bn0, be1, bn1 = poly.bounds

            zg_c = dem.sample_nmt(c_pt.x, c_pt.y)
            z_ground = round(min(dem.sample_nmt(e, n) for e, n in ext_ccw), 2)

            # OSM named building, explicit height & ground-floor POIs (amenity, shop, office)
            osm_name, osm_h = "", None
            if osm.bldg_tree is not None:
                for ci in osm.bldg_tree.query(c_pt):
                    ob = osm.buildings[int(ci)]
                    if ob["geom"].contains(c_pt):
                        osm_name = ob["tags"].get("name", "")
                        if ob["tags"].get("height"):
                            try:
                                osm_h = float(re.sub(r"[^0-9.]", "", ob["tags"]["height"]))
                            except ValueError:
                                pass
                        break

            bldg_usages = []
            bldg_pois = []
            if getattr(osm, "poi_tree", None) is not None:
                p_env = poly.buffer(1.0)
                for pi in osm.poi_tree.query(p_env):
                    po = osm.pois[int(pi)]
                    if p_env.contains(po["geom"]):
                        u_code = f"{po['kind']}:{po['value']}"
                        if u_code not in bldg_usages:
                            bldg_usages.append(u_code)
                        lbl = f"{po['name']} ({u_code})" if po["name"] else u_code
                        if lbl not in bldg_pois:
                            bldg_pois.append(lbl)
            pois_str = "; ".join(bldg_pois[:4])

            h_est = round(max(2.8, storeys * FLOOR_SCALE.get(cat, 3.2) + (1.0 if storeys >= 3 else 0.6)), 2)
            ndsm = dem.sample_ndsm_box(be0, bn0, be1, bn1)
            if ndsm is not None:
                h_p75 = float(np.percentile(ndsm, 75))
                if storeys == 1 and poly.area < 160.0 and h_p75 > 9.0:
                    height, h_src, h_status = h_est, "BDOT10k storeys (filtered canopy)", "estimated"
                else:
                    height, h_src, h_status = round(max(2.8, h_p75), 2), "GUGiK NMPT-NMT (LiDAR 1m)", "measured"
            elif osm_h and 2.5 <= osm_h <= 200.0:
                height, h_src, h_status = round(osm_h, 2), "OpenStreetMap measured height", "measured"
            else:
                height, h_src, h_status = h_est, "BDOT10k storeys (NMPT-calibrated)", "estimated"

            z_roof = round(zg_c + height, 2)
            if z_roof > z_max_all:
                z_max_all = z_roof

            osiedle_nm = bdot.find_osiedle(c_pt)
            disp_name = osm_name or extra or f"{fn.capitalize()} ({osiedle_nm})"

            # Binary walls
            y0, y1 = z_ground - Z_REF, z_roof - Z_REF
            m = len(ext_ccw)
            w_arr = np.empty((m * 6, 3), dtype=np.float32)
            for i in range(m):
                ea, na = ext_ccw[i]
                eb, nb = ext_ccw[(i + 1) % m]
                xa, za = ea - center_e, -(na - center_n)
                xb, zb = eb - center_e, -(nb - center_n)
                k = i * 6
                w_arr[k] = (xa, y0, za); w_arr[k + 1] = (xb, y0, zb); w_arr[k + 2] = (xb, y1, zb)
                w_arr[k + 3] = (xa, y0, za); w_arr[k + 4] = (xb, y1, zb); w_arr[k + 5] = (xa, y1, za)
            wall_chunks.append(w_arr)
            wall_ids.append(np.full(m * 2, b_idx, dtype=np.uint32))

            # Binary roof
            r_tris = triangulate_polygon_to_tris_2d(poly)
            if r_tris:
                r_arr = np.empty((len(r_tris) * 3, 3), dtype=np.float32)
                for ti, (pa, pb, pc) in enumerate(r_tris):
                    k = ti * 3
                    r_arr[k] = (pa[0] - center_e, y1, -(pa[1] - center_n))
                    r_arr[k + 1] = (pc[0] - center_e, y1, -(pc[1] - center_n))
                    r_arr[k + 2] = (pb[0] - center_e, y1, -(pb[1] - center_n))
                roof_chunks.append(r_arr)
                roof_ids.append(np.full(len(r_tris), b_idx, dtype=np.uint32))

            records.append({
                "id": f"BLDG_{b_idx+1:05d}",
                "name": disp_name, "cat_i": cat_i, "cat": cat, "bldg_class": CAT_CLASS[cat],
                "fn": fn, "st": storeys, "h": round(z_roof - z_ground, 1),
                "zg": z_ground, "zr": z_roof, "h_src": h_src, "h_status": h_status,
                "area": round(poly.area, 1), "osiedle": osiedle_nm,
                "egib": p.get("identyfikatorEGiB", ""), "ver": p.get("wersja", ""),
                "usages": bldg_usages[:4], "pois": pois_str,
                "ce": round(c_pt.x, 1), "cn": round(c_pt.y, 1), "ext": ext_ccw,
            })

    return {
        "records": records,
        "cat_list": CAT_LIST,
        "wall_pos": np.concatenate(wall_chunks, axis=0) if wall_chunks else np.zeros((0, 3), dtype=np.float32),
        "wall_ids": np.concatenate(wall_ids, axis=0) if wall_ids else np.zeros((0,), dtype=np.uint32),
        "roof_pos": np.concatenate(roof_chunks, axis=0) if roof_chunks else np.zeros((0, 3), dtype=np.float32),
        "roof_ids": np.concatenate(roof_ids, axis=0) if roof_ids else np.zeros((0,), dtype=np.uint32),
        "z_max": z_max_all,
    }
