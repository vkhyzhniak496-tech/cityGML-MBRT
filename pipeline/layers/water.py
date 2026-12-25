"""wtr:WaterBody layer builder (BDOT10k OT_PTWP_A)."""
import numpy as np

from pipeline.config import Z_REF
from pipeline.geo_utils import iter_polygons, triangulate_polygon_to_tris_2d


def build_water_layer(bdot, dem, center_e, center_n):
    bdot_water = bdot.load_layer("OT_PTWP_A")
    chunks, face_ids, records = [], [], []

    for wf in bdot_water:
        p = wf["props"]
        for poly in iter_polygons(wf["geom"], 25.0):
            tris_2d = triangulate_polygon_to_tris_2d(poly, densify_step=40.0)
            if not tris_2d:
                continue
            ext_c = list(poly.exterior.coords)
            zs = [dem.sample_nmt(e, n) for e, n in ext_c[::max(1, len(ext_c) // 20)]]
            z_w = round(float(np.percentile(zs, 25)) + 0.12, 2)
            arr = np.empty((len(tris_2d) * 3, 3), dtype=np.float32)
            for ti, (pa, pb, pc) in enumerate(tris_2d):
                k = ti * 3
                arr[k] = (pa[0] - center_e, z_w - Z_REF, -(pa[1] - center_n))
                arr[k + 1] = (pc[0] - center_e, z_w - Z_REF, -(pc[1] - center_n))
                arr[k + 2] = (pb[0] - center_e, z_w - Z_REF, -(pb[1] - center_n))
            chunks.append(arr)
            face_ids.append(np.full(len(tris_2d), len(records), dtype=np.uint32))
            records.append({
                "id": f"WTR_{len(records)+1:03d}",
                "name": p.get("nazwa") or p.get("rodzaj", "Woda powierzchniowa"),
                "kind": p.get("rodzaj", "woda stojąca"),
                "zw": z_w, "poly": poly,
            })

    return {
        "water_pos": np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), dtype=np.float32),
        "water_ids": np.concatenate(face_ids, axis=0) if face_ids else np.zeros((0,), dtype=np.uint32),
        "records": records,
    }
