"""dem:ReliefFeature / dem:TINRelief layer builder for Mokotow OT_ADMS_A."""
import numpy as np
from shapely.geometry import Point

from pipeline.config import Z_OFF_TERRAIN, Z_REF


def build_relief_layer(bdot, dem):
    mok_poly = bdot.mokotow_poly
    prep_mok = bdot.prep_mokotow
    e_min, n_min, e_max, n_max = mok_poly.bounds
    center_e = (e_min + e_max) / 2.0
    center_n = (n_min + n_max) / 2.0

    # WebGL terrain mesh (~35m spacing, masked strictly to Mokotow polygon)
    t_cols, t_rows = 240, 176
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
            zv = dem.sample_nmt(e_val, n_val)
            t_elev[r, c] = zv
            t_pos[idx] = (e_val - center_e, zv + Z_OFF_TERRAIN - Z_REF, z_local)
            t_uv[idx] = (u, v)
            t_in[r, c] = prep_mok.contains(Point(e_val, n_val))

    z_min_terr = float(t_elev[t_in].min())
    z_max_terr = float(t_elev[t_in].max())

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

    # 3D Administrative border polyline
    border_pos = np.array(
        [[e - center_e, dem.sample_nmt(e, n) + 0.6 - Z_REF, -(n - center_n)] for e, n in mok_poly.exterior.coords],
        dtype=np.float32,
    )

    # Analytic 160x120 heightfield for 0.005ms cursor elevation probing
    hf_cols, hf_rows = 160, 120
    heightfield = dem.build_heightfield(e_min, n_min, e_max, n_max, hf_cols, hf_rows)

    # CityGML 3.0 TINRelief (90m grid masked to Mokotow)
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
            p00 = (es_g[c], ns_g[r], dem.sample_nmt(es_g[c], ns_g[r]))
            p10 = (es_g[c + 1], ns_g[r], dem.sample_nmt(es_g[c + 1], ns_g[r]))
            p11 = (es_g[c + 1], ns_g[r + 1], dem.sample_nmt(es_g[c + 1], ns_g[r + 1]))
            p01 = (es_g[c], ns_g[r + 1], dem.sample_nmt(es_g[c], ns_g[r + 1]))
            tin_tris_gml.append((p00, p10, p11, p00))
            tin_tris_gml.append((p00, p11, p01, p00))

    return {
        "terrain_pos": t_pos,
        "terrain_uv": t_uv,
        "terrain_idx": t_indices,
        "border_pos": border_pos,
        "heightfield": heightfield,
        "hf_meta": {"cols": hf_cols, "rows": hf_rows, "e_min": e_min, "n_min": n_min, "e_max": e_max, "n_max": n_max},
        "tin_tris_gml": tin_tris_gml,
        "z_min_terr": z_min_terr,
        "z_max_terr": z_max_terr,
        "center_e": center_e,
        "center_n": center_n,
        "width_m": e_max - e_min,
        "height_m": n_max - n_min,
    }
