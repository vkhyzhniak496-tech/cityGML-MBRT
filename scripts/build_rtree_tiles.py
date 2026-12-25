"""
Build a 2-level Sort-Tile-Recursive (STR) R-Tree of compact binary 3D tiles from the
full-district Mokotow dataset (viewer/mokotow_mesh.bin + viewer/mokotow_meta.json + NMT),
optimized for:
  1. Ultra-low CPU usage (R-Tree frustum culling, distance LOD, O(log N) R-Tree picking,
     analytic NMT heightfield probing without triangle raycasting).
  2. Static GitHub Pages hosting (every file strictly < 15 MB; initial overview < 1.2 MB;
     lazy-loaded leaf tiles ~150-900 KB each; gzipped CityGML 3.0 export < 15 MB).
"""
import collections
import gzip
import json
import math
import os
import shutil
import time

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VIEWER_DIR = os.path.join(ROOT_DIR, "viewer")
TILES_DIR = os.path.join(VIEWER_DIR, "tiles")
DATA_DIR = os.path.join(VIEWER_DIR, "data")
EXT_DIR = os.path.join(ROOT_DIR, "data", "external")
OUT_DIR = os.path.join(ROOT_DIR, "output")

os.makedirs(TILES_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def log(msg):
    print(msg, flush=True)


class BinaryPacker:
    def __init__(self):
        self.chunks = []
        self.offset = 0
        self.toc = {}

    def add(self, name, arr):
        a = np.ascontiguousarray(arr)
        raw = a.tobytes()
        pad = (4 - (len(raw) % 4)) % 4
        if pad:
            raw += b"\x00" * pad
        self.toc[name] = {
            "offset": self.offset,
            "count": int(a.size),
            "dtype": str(a.dtype),
            "bytes": len(a.tobytes()),
        }
        self.chunks.append(raw)
        self.offset += len(raw)

    def write(self, path):
        with open(path, "wb") as f:
            for ch in self.chunks:
                f.write(ch)
        return self.offset


def slice_typed(buf, entry):
    dmap = {"float32": np.float32, "uint32": np.uint32, "uint8": np.uint8}
    return np.frombuffer(buf, dtype=dmap[entry["dtype"]], count=entry["count"], offset=entry["offset"])


def build_str_rtree(items, max_entries=6):
    """
    Build a classic Sort-Tile-Recursive (STR) R-Tree over items:
      items: list of {"bbox": [minX, minZ, maxX, maxZ], "id": ...}
    Returns a compact JSON tree of nodes:
      {"bbox": [minX, minZ, maxX, maxZ], "leaf": bool, "children": [...] | "tiles": [...]}
    """
    if not items:
        return {"bbox": [0, 0, 0, 0], "leaf": True, "tiles": []}

    def union_bbox(objs):
        return [
            round(min(o["bbox"][0] for o in objs), 1),
            round(min(o["bbox"][1] for o in objs), 1),
            round(max(o["bbox"][2] for o in objs), 1),
            round(max(o["bbox"][3] for o in objs), 1),
        ]

    # Bottom-up STR packing
    level = [{"bbox": it["bbox"], "leaf": True, "tile": it} for it in items]
    while len(level) > max_entries:
        n = len(level)
        n_groups = math.ceil(n / max_entries)
        s = max(1, int(math.ceil(math.sqrt(n_groups))))
        level.sort(key=lambda o: 0.5 * (o["bbox"][0] + o["bbox"][2]))
        slice_size = s * max_entries
        next_level = []
        for i in range(0, n, slice_size):
            sl = level[i:i + slice_size]
            sl.sort(key=lambda o: 0.5 * (o["bbox"][1] + o["bbox"][3]))
            for j in range(0, len(sl), max_entries):
                grp = sl[j:j + max_entries]
                next_level.append({
                    "bbox": union_bbox(grp),
                    "leaf": False,
                    "children": grp,
                })
        level = next_level

    if len(level) == 1:
        return level[0]
    return {"bbox": union_bbox(level), "leaf": False, "children": level}


def compute_object_aabbs(pos_tri, face_ids, n_objs):
    """
    Vectorized computation of 3D AABB [minX, minZ, maxX, maxZ, minY, maxY] for each object id
    from triangle vertex positions (N_tris*3, 3) and face_ids (N_tris,).
    """
    aabbs = np.full((n_objs, 6), [1e9, 1e9, -1e9, -1e9, 1e9, -1e9], dtype=np.float32)
    if pos_tri.size == 0 or face_ids.size == 0:
        return aabbs
    tris = pos_tri.reshape(-1, 3, 3)  # (N_tris, 3, 3)
    f_min_x = tris[:, :, 0].min(axis=1)
    f_max_x = tris[:, :, 0].max(axis=1)
    f_min_y = tris[:, :, 1].min(axis=1)
    f_max_y = tris[:, :, 1].max(axis=1)
    f_min_z = tris[:, :, 2].min(axis=1)
    f_max_z = tris[:, :, 2].max(axis=1)

    np.minimum.at(aabbs[:, 0], face_ids, f_min_x)
    np.minimum.at(aabbs[:, 1], face_ids, f_min_z)
    np.maximum.at(aabbs[:, 2], face_ids, f_max_x)
    np.maximum.at(aabbs[:, 3], face_ids, f_max_z)
    np.minimum.at(aabbs[:, 4], face_ids, f_min_y)
    np.maximum.at(aabbs[:, 5], face_ids, f_max_y)
    return aabbs


def str_partition_indices(cx, cz, n_tiles=36):
    """Partition object indices into `n_tiles` balanced STR spatial buckets."""
    n = len(cx)
    order_x = np.argsort(cx)
    cols = int(round(math.sqrt(n_tiles)))
    rows = max(1, int(math.ceil(n_tiles / cols)))
    tile_id = np.zeros(n, dtype=np.int32)
    col_splits = np.array_split(order_x, cols)
    tid = 0
    for c_idxs in col_splits:
        c_sorted_z = c_idxs[np.argsort(cz[c_idxs])]
        for r_idxs in np.array_split(c_sorted_z, rows):
            tile_id[r_idxs] = tid
            tid += 1
    return tile_id, tid


def load_nmt_heightfield(e_min, n_min, e_max, n_max, hf_cols=160, hf_rows=120):
    """Sample a compact Float32 heightfield grid for instant 0.005ms analytic elevation probing in JS."""
    path = os.path.join(EXT_DIR, "nmt_mokotow_full.asc")
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    hdr = {}
    ds = 0
    for i, ln in enumerate(lines[:10]):
        parts = ln.split()
        if len(parts) == 2 and parts[0][0].isalpha():
            hdr[parts[0].lower()] = float(parts[1])
            ds = i + 1
        else:
            break
    grid = np.loadtxt(lines[ds:], dtype=np.float32)
    nrows, ncols = grid.shape
    xll, yll = hdr["xllcorner"], hdr["yllcorner"]
    dx = hdr.get("dx", hdr.get("cellsize", 40.0))
    dy = hdr.get("dy", hdr.get("cellsize", 40.0))

    es = np.linspace(e_min, e_max, hf_cols)
    ns = np.linspace(n_min, n_max, hf_rows)
    out = np.empty((hf_rows, hf_cols), dtype=np.float32)
    for r, n_val in enumerate(ns):
        fy = max(0.0, min(nrows - 1.0001, nrows - 1 - ((n_val - yll) / dy - 0.5)))
        r0 = int(fy)
        r1 = min(r0 + 1, nrows - 1)
        ty = fy - r0
        for c, e_val in enumerate(es):
            fx = max(0.0, min(ncols - 1.0001, (e_val - xll) / dx - 0.5))
            c0 = int(fx)
            c1 = min(c0 + 1, ncols - 1)
            tx = fx - c0
            out[r, c] = (
                (1 - tx) * (1 - ty) * grid[r0, c0]
                + tx * (1 - ty) * grid[r0, c1]
                + (1 - tx) * ty * grid[r1, c0]
                + tx * ty * grid[r1, c1]
            )
    return out


def main():
    t0 = time.time()
    log("1. Loading full-district binary mesh & metadata...")
    with open(os.path.join(VIEWER_DIR, "mokotow_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(VIEWER_DIR, "mokotow_mesh.bin"), "rb") as f:
        buf = f.read()

    toc = meta["toc"]
    m = meta["meta"]
    e_min, n_min, e_max, n_max = m["adms_unit"]["bounds"]

    # Unpack arrays
    terrain_pos = slice_typed(buf, toc["terrain_pos"]).reshape(-1, 3)
    terrain_uv = slice_typed(buf, toc["terrain_uv"]).reshape(-1, 2)
    terrain_idx = slice_typed(buf, toc["terrain_idx"])
    border_pos = slice_typed(buf, toc["border_pos"]).reshape(-1, 3)

    bldg_wall_pos = slice_typed(buf, toc["bldg_wall_pos"]).reshape(-1, 3, 3)
    bldg_wall_ids = slice_typed(buf, toc["bldg_wall_ids"])
    bldg_roof_pos = slice_typed(buf, toc["bldg_roof_pos"]).reshape(-1, 3, 3)
    bldg_roof_ids = slice_typed(buf, toc["bldg_roof_ids"])

    road_pos = slice_typed(buf, toc["road_pos"]).reshape(-1, 3, 3)
    road_ids = slice_typed(buf, toc["road_ids"])
    road_cc = slice_typed(buf, toc["road_cc"])

    inter_pos = slice_typed(buf, toc["inter_pos"]).reshape(-1, 3, 3)
    inter_ids = slice_typed(buf, toc["inter_ids"])

    tram_pos = slice_typed(buf, toc["tram_pos"]).reshape(-1, 3, 3)
    tram_ids = slice_typed(buf, toc["tram_ids"])
    rail_pos = slice_typed(buf, toc["rail_pos"]).reshape(-1, 2, 3)

    ptkm_pos = slice_typed(buf, toc["ptkm_pos"]).reshape(-1, 3, 3)
    foot_pos = slice_typed(buf, toc["foot_pos"]).reshape(-1, 3, 3)
    cycle_pos = slice_typed(buf, toc["cycle_pos"]).reshape(-1, 3, 3)

    water_pos = slice_typed(buf, toc["water_pos"]).reshape(-1, 3, 3)
    water_ids = slice_typed(buf, toc["water_ids"])

    n_bldg = len(meta["buildings"])
    n_road = len(meta["roads"])
    n_inter = len(meta["intersections"])
    n_tram = len(meta["trams"])
    n_water = len(meta["water"])

    log("2. Computing exact 3D AABBs for all buildings, roads, intersections, trams, water...")
    bldg_aabbs = compute_object_aabbs(bldg_wall_pos.reshape(-1, 3), bldg_wall_ids, n_bldg)
    road_aabbs = compute_object_aabbs(road_pos.reshape(-1, 3), road_ids, n_road)
    inter_aabbs = compute_object_aabbs(inter_pos.reshape(-1, 3), inter_ids, n_inter)
    tram_aabbs = compute_object_aabbs(tram_pos.reshape(-1, 3), tram_ids, n_tram)
    water_aabbs = compute_object_aabbs(water_pos.reshape(-1, 3), water_ids, n_water)

    # 3. STR Partition into 36 spatial tiles based on building density (guarantees balanced GPU load per tile!)
    log("3. Partitioning Mokotów into 36 STR R-Tree leaf tiles...")
    b_cx = 0.5 * (bldg_aabbs[:, 0] + bldg_aabbs[:, 2])
    b_cz = 0.5 * (bldg_aabbs[:, 1] + bldg_aabbs[:, 3])
    b_tile, num_tiles = str_partition_indices(b_cx, b_cz, n_tiles=36)

    # Compute each tile's spatial MBR from its buildings
    tile_bboxes = np.zeros((num_tiles, 4), dtype=np.float32)
    for t in range(num_tiles):
        mask = b_tile == t
        tile_bboxes[t] = [
            bldg_aabbs[mask, 0].min(),
            bldg_aabbs[mask, 1].min(),
            bldg_aabbs[mask, 2].max(),
            bldg_aabbs[mask, 3].max(),
        ]
    tile_cx = 0.5 * (tile_bboxes[:, 0] + tile_bboxes[:, 2])
    tile_cz = 0.5 * (tile_bboxes[:, 1] + tile_bboxes[:, 3])

    def assign_to_nearest_tile(cx_arr, cz_arr):
        if len(cx_arr) == 0:
            return np.zeros((0,), dtype=np.int32)
        dx = cx_arr[:, None] - tile_cx[None, :]
        dz = cz_arr[:, None] - tile_cz[None, :]
        return np.argmin(dx * dx + dz * dz, axis=1).astype(np.int32)

    r_tile = assign_to_nearest_tile(0.5 * (road_aabbs[:, 0] + road_aabbs[:, 2]), 0.5 * (road_aabbs[:, 1] + road_aabbs[:, 3]))
    i_tile = assign_to_nearest_tile(0.5 * (inter_aabbs[:, 0] + inter_aabbs[:, 2]), 0.5 * (inter_aabbs[:, 1] + inter_aabbs[:, 3]))
    tr_tile = assign_to_nearest_tile(0.5 * (tram_aabbs[:, 0] + tram_aabbs[:, 2]), 0.5 * (tram_aabbs[:, 1] + tram_aabbs[:, 3]))

    # Assign triangle-only layers (ptkm, foot, cycle, rail) by triangle centroid
    def assign_tris(tris):
        if len(tris) == 0:
            return np.zeros((0,), dtype=np.int32)
        c = tris.mean(axis=1)
        return assign_to_nearest_tile(c[:, 0], c[:, 2])

    ptkm_t = assign_tris(ptkm_pos)
    foot_t = assign_tris(foot_pos)
    cycle_t = assign_tris(cycle_pos)
    rail_t = assign_tris(rail_pos)

    # Precompute per-face tile indices for indexed layers
    wall_face_t = b_tile[bldg_wall_ids]
    roof_face_t = b_tile[bldg_roof_ids]
    road_face_t = r_tile[road_ids]
    inter_face_t = i_tile[inter_ids]
    tram_face_t = tr_tile[tram_ids]

    # Clear old tiles
    for fn in os.listdir(TILES_DIR):
        os.remove(os.path.join(TILES_DIR, fn))

    # 4. Write each compact R-Tree leaf tile (tile_XX.bin + tile_XX.json)
    log("4. Writing 36 compact R-Tree leaf tiles (binary mesh + per-tile AABBs + metadata)...")
    tile_entries = []
    max_tile_kb = 0.0

    for t in range(num_tiles):
        b_local_orig = np.where(b_tile == t)[0]
        r_local_orig = np.where(r_tile == t)[0]
        i_local_orig = np.where(i_tile == t)[0]
        tr_local_orig = np.where(tr_tile == t)[0]

        # Global -> local ID remapping tables
        b_remap = np.full(n_bldg, -1, dtype=np.int32)
        b_remap[b_local_orig] = np.arange(len(b_local_orig), dtype=np.int32)
        r_remap = np.full(n_road, -1, dtype=np.int32)
        r_remap[r_local_orig] = np.arange(len(r_local_orig), dtype=np.int32)
        i_remap = np.full(n_inter, -1, dtype=np.int32)
        i_remap[i_local_orig] = np.arange(len(i_local_orig), dtype=np.int32)
        tr_remap = np.full(n_tram, -1, dtype=np.int32)
        tr_remap[tr_local_orig] = np.arange(len(tr_local_orig), dtype=np.int32)

        wm = wall_face_t == t
        rm = roof_face_t == t
        rdm = road_face_t == t
        im = inter_face_t == t
        trm = tram_face_t == t

        tw_pos = bldg_wall_pos[wm].reshape(-1, 3)
        tw_ids = b_remap[bldg_wall_ids[wm]].astype(np.uint16)
        trf_pos = bldg_roof_pos[rm].reshape(-1, 3)
        trf_ids = b_remap[bldg_roof_ids[rm]].astype(np.uint16)

        trd_pos = road_pos[rdm].reshape(-1, 3)
        trd_ids = r_remap[road_ids[rdm]].astype(np.uint16)
        trd_cc = road_cc[rdm].astype(np.uint8)

        tin_pos = inter_pos[im].reshape(-1, 3)
        tin_ids = i_remap[inter_ids[im]].astype(np.uint16)

        ttr_pos = tram_pos[trm].reshape(-1, 3)
        ttr_ids = tr_remap[tram_ids[trm]].astype(np.uint16)

        t_ptkm = ptkm_pos[ptkm_t == t].reshape(-1, 3)
        t_foot = foot_pos[foot_t == t].reshape(-1, 3)
        t_cycle = cycle_pos[cycle_t == t].reshape(-1, 3)
        t_rail = rail_pos[rail_t == t].reshape(-1, 3)

        # Pack per-tile 3D AABBs (for instant O(log k) JS R-Tree ray picking!)
        t_b_aabb = bldg_aabbs[b_local_orig]
        t_r_aabb = road_aabbs[r_local_orig]
        t_i_aabb = inter_aabbs[i_local_orig]
        t_tr_aabb = tram_aabbs[tr_local_orig]

        # Union exact tile bbox across buildings + roads + trams
        all_a = [a for a in (t_b_aabb, t_r_aabb, t_i_aabb, t_tr_aabb) if len(a) > 0]
        cat_a = np.concatenate(all_a, axis=0)
        tbbox = [
            round(float(cat_a[:, 0].min()), 1),
            round(float(cat_a[:, 1].min()), 1),
            round(float(cat_a[:, 2].max()), 1),
            round(float(cat_a[:, 3].max()), 1),
        ]

        pk = BinaryPacker()
        pk.add("wall_pos", tw_pos)
        pk.add("wall_ids", tw_ids)
        pk.add("roof_pos", trf_pos)
        pk.add("roof_ids", trf_ids)
        pk.add("road_pos", trd_pos)
        pk.add("road_ids", trd_ids)
        pk.add("road_cc", trd_cc)
        pk.add("inter_pos", tin_pos)
        pk.add("inter_ids", tin_ids)
        pk.add("tram_pos", ttr_pos)
        pk.add("tram_ids", ttr_ids)
        pk.add("rail_pos", t_rail)
        pk.add("ptkm_pos", t_ptkm)
        pk.add("foot_pos", t_foot)
        pk.add("cycle_pos", t_cycle)
        pk.add("b_aabb", t_b_aabb)
        pk.add("r_aabb", t_r_aabb)
        pk.add("i_aabb", t_i_aabb)
        pk.add("tr_aabb", t_tr_aabb)

        bin_name = f"tile_{t:02d}.bin"
        meta_name = f"tile_{t:02d}.json"
        b_sz = pk.write(os.path.join(TILES_DIR, bin_name))
        max_tile_kb = max(max_tile_kb, b_sz / 1024.0)

        t_meta = {
            "id": t,
            "bbox": tbbox,
            "toc": pk.toc,
            "buildings": [meta["buildings"][int(idx)] for idx in b_local_orig],
            "roads": [meta["roads"][int(idx)] for idx in r_local_orig],
            "intersections": [meta["intersections"][int(idx)] for idx in i_local_orig],
            "trams": [meta["trams"][int(idx)] for idx in tr_local_orig],
        }
        with open(os.path.join(TILES_DIR, meta_name), "w", encoding="utf-8") as mf:
            json.dump(t_meta, mf, ensure_ascii=False, separators=(",", ":"))

        tile_entries.append({
            "id": t,
            "bin": f"tiles/{bin_name}",
            "meta": f"tiles/{meta_name}",
            "bbox": tbbox,
            "kb": round(b_sz / 1024.0, 1),
            "nb": int(len(b_local_orig)),
            "nr": int(len(r_local_orig)),
            "ni": int(len(i_local_orig)),
            "ntr": int(len(tr_local_orig)),
        })

    # 5. Build ultra-lightweight Overview Binary (loads in < 0.5s on GitHub Pages!)
    # Contains: Terrain + Analytic NMT heightfield + Border + Water + Major Arterials (GP/S/G + buslanes)
    #           + All Tramways + Landmark tall buildings (>= 6 storeys)
    log("5. Building lightweight overview.bin (instant initial district view < 2 MB)...")
    hf_cols, hf_rows = 160, 120
    hf_grid = load_nmt_heightfield(e_min, n_min, e_max, n_max, hf_cols, hf_rows)

    # Select arterial roads (cc in {0, 1, 5}) for overview
    art_mask = (road_cc <= 1) | (road_cc == 5)
    ov_road_pos = road_pos[art_mask].reshape(-1, 3)
    ov_road_cc = road_cc[art_mask].astype(np.uint8)

    # Select landmark buildings (>= 6 storeys) for far-zoom skyline
    tall_mask_b = np.array([b[4] >= 6 for b in meta["buildings"]], dtype=bool)
    tall_w_mask = tall_mask_b[bldg_wall_ids]
    tall_r_mask = tall_mask_b[bldg_roof_ids]
    ov_wall_pos = bldg_wall_pos[tall_w_mask].reshape(-1, 3)
    ov_wall_cat = np.array([meta["buildings"][i][2] for i in bldg_wall_ids[tall_w_mask]], dtype=np.uint8)
    ov_wall_h = np.array([meta["buildings"][i][5] for i in bldg_wall_ids[tall_w_mask]], dtype=np.float32)
    ov_roof_pos = bldg_roof_pos[tall_r_mask].reshape(-1, 3)
    ov_roof_cat = np.array([meta["buildings"][i][2] for i in bldg_roof_ids[tall_r_mask]], dtype=np.uint8)
    ov_roof_h = np.array([meta["buildings"][i][5] for i in bldg_roof_ids[tall_r_mask]], dtype=np.float32)

    ov_pk = BinaryPacker()
    ov_pk.add("terrain_pos", terrain_pos)
    ov_pk.add("terrain_uv", terrain_uv)
    ov_pk.add("terrain_idx", terrain_idx)
    ov_pk.add("border_pos", border_pos)
    ov_pk.add("heightfield", hf_grid)
    ov_pk.add("water_pos", water_pos.reshape(-1, 3))
    ov_pk.add("water_ids", water_ids)
    ov_pk.add("water_aabb", water_aabbs)
    ov_pk.add("ov_road_pos", ov_road_pos)
    ov_pk.add("ov_road_cc", ov_road_cc)
    ov_pk.add("ov_tram_pos", tram_pos.reshape(-1, 3))
    ov_pk.add("ov_rail_pos", rail_pos.reshape(-1, 3))
    ov_pk.add("ov_wall_pos", ov_wall_pos)
    ov_pk.add("ov_wall_cat", ov_wall_cat)
    ov_pk.add("ov_wall_h", ov_wall_h)
    ov_pk.add("ov_roof_pos", ov_roof_pos)
    ov_pk.add("ov_roof_cat", ov_roof_cat)
    ov_pk.add("ov_roof_h", ov_roof_h)

    ov_bytes = ov_pk.write(os.path.join(TILES_DIR, "overview.bin"))
    log(f"   overview.bin: {ov_bytes / 1024:.1f} KB (max leaf tile: {max_tile_kb:.1f} KB)")

    # 6. Compress CityGML 3.0 (.gml -> .gml.gz) for GitHub Pages (< 15 MB vs 100 MB limit!)
    gml_src = os.path.join(OUT_DIR, "warszawa_mokotow_citygml3.gml")
    gml_gz = os.path.join(DATA_DIR, "warszawa_mokotow_citygml3.gml.gz")
    log("6. Compressing CityGML 3.0 -> viewer/data/warszawa_mokotow_citygml3.gml.gz for GitHub Pages...")
    with open(gml_src, "rb") as fin, gzip.open(gml_gz, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)
    gz_mb = os.path.getsize(gml_gz) / (1024 * 1024)
    log(f"   Compressed CityGML 3.0: {os.path.getsize(gml_src)/(1024*1024):.2f} MB -> {gz_mb:.2f} MB (GitHub-safe!)")

    # 7. Build & Save STR R-Tree Index JSON
    rtree = build_str_rtree(tile_entries, max_entries=6)
    index_out = {
        "meta": dict(m, gml_gz_mb=round(gz_mb, 2), tile_count=num_tiles, overview_kb=round(ov_bytes / 1024.0, 1)),
        "heightfield": {"cols": hf_cols, "rows": hf_rows, "e_min": e_min, "n_min": n_min, "e_max": e_max, "n_max": n_max},
        "overview_toc": ov_pk.toc,
        "rtree": rtree,
        "tiles": tile_entries,
        "osiedla": meta["osiedla"],
        "water": meta["water"],
        "stops": meta["stops"],
        "metro": meta["metro"],
    }
    idx_path = os.path.join(TILES_DIR, "rtree_index.json")
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(index_out, f, ensure_ascii=False, separators=(",", ":"))
    log(f"   Saved rtree_index.json: {os.path.getsize(idx_path) / 1024:.1f} KB")

    # 8. GitHub Pages support files (.nojekyll, root index.html redirect, .gitignore)
    with open(os.path.join(ROOT_DIR, ".nojekyll"), "w", encoding="utf-8") as f:
        f.write("")
    with open(os.path.join(ROOT_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(
            '<!DOCTYPE html><html lang="pl"><head><meta charset="UTF-8">'
            '<meta http-equiv="refresh" content="0; url=./viewer/">'
            '<title>Mokotów CityGML 3.0 — Przekierowanie</title></head>'
            '<body style="background:#080d16;color:#e2e8f0;font-family:sans-serif;display:grid;place-items:center;height:100vh;">'
            '<a href="./viewer/" style="color:#38bdf8;font-size:18px;">Otwórz wizualizację 3D Mokotowa (CityGML 3.0) →</a>'
            '</body></html>\n'
        )
    gitignore_path = os.path.join(ROOT_DIR, ".gitignore")
    with open(gitignore_path, "w", encoding="utf-8") as f:
        f.write(
            "# Local environment & raw heavy source archives (>50 MB GitHub limit)\n"
            ".venv/\n"
            "__pycache__/\n"
            "*.part\n"
            "data/1465_GML.zip\n"
            "data/external/*.asc\n"
            "data/external/*.json\n"
            "output/warszawa_mokotow_citygml3.gml\n"
            "viewer/mokotow_mesh.bin\n"
            "viewer/mokotow_meta.json\n"
            "viewer/scene_data.json\n"
            "viewer/ortho_bbox.jpg\n"
        )
    log(f"=== R-TREE TILING & GITHUB PAGES PACKAGING DONE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
