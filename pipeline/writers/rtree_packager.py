"""
STR R-Tree spatial tile packager for GitHub Pages & 0%-idle-CPU WebGL viewer:
  - Partitions Mokotów into 36 balanced STR R-Tree leaf tiles (buildings, lane-level roads,
    lane markings, intersections, individual rail/tram tracks + double rails + sleepers,
    footpaths, cycleways, OT_PTKM_A, roadside green medians, and per-object 3D AABBs).
  - Builds compact overview.bin (terrain, analytic heightfield, border, water, merged
    veg:PlantCover layers, instanced BDOT10k trees [5,200+], arterial roads, individual
    tracks/rails, and landmark towers >= 6 storeys).
"""
import json
import math
import os
import time

import numpy as np

from pipeline.config import (
    SRS_NAME,
    TILES_DIR,
    Z_OFF_BUS_LANE,
    Z_OFF_INTERSECTION,
    Z_OFF_MEDIAN,
    Z_OFF_PLANTCOVER,
    Z_OFF_PTKM,
    Z_OFF_SKDR_CYCLE,
    Z_OFF_SKJZ_ROAD,
    Z_OFF_SKTR_TRACK,
    Z_REF,
)
from pipeline.geo_utils import BinaryPacker


def _compute_aabbs(pos_tri, face_ids, n_objs):
    aabbs = np.full((n_objs, 6), [1e9, 1e9, -1e9, -1e9, 1e9, -1e9], dtype=np.float32)
    if pos_tri.size == 0 or face_ids.size == 0:
        return aabbs
    tris = pos_tri.reshape(-1, 3, 3)
    np.minimum.at(aabbs[:, 0], face_ids, tris[:, :, 0].min(axis=1))
    np.minimum.at(aabbs[:, 1], face_ids, tris[:, :, 2].min(axis=1))
    np.maximum.at(aabbs[:, 2], face_ids, tris[:, :, 0].max(axis=1))
    np.maximum.at(aabbs[:, 3], face_ids, tris[:, :, 2].max(axis=1))
    np.minimum.at(aabbs[:, 4], face_ids, tris[:, :, 1].min(axis=1))
    np.maximum.at(aabbs[:, 5], face_ids, tris[:, :, 1].max(axis=1))
    return aabbs


def _str_partition(cx, cz, n_tiles=36):
    n = len(cx)
    order_x = np.argsort(cx)
    cols = int(round(math.sqrt(n_tiles)))
    rows = max(1, int(math.ceil(n_tiles / cols)))
    tile_id = np.zeros(n, dtype=np.int32)
    tid = 0
    for c_idxs in np.array_split(order_x, cols):
        c_sorted = c_idxs[np.argsort(cz[c_idxs])]
        for r_idxs in np.array_split(c_sorted, rows):
            tile_id[r_idxs] = tid
            tid += 1
    return tile_id, tid


def _build_str_rtree(items, max_entries=6):
    def ub(objs):
        return [
            round(min(o["bbox"][0] for o in objs), 1),
            round(min(o["bbox"][1] for o in objs), 1),
            round(max(o["bbox"][2] for o in objs), 1),
            round(max(o["bbox"][3] for o in objs), 1),
        ]

    level = [{"bbox": it["bbox"], "leaf": True, "tile": it} for it in items]
    while len(level) > max_entries:
        n = len(level)
        s = max(1, int(math.ceil(math.sqrt(math.ceil(n / max_entries)))))
        level.sort(key=lambda o: 0.5 * (o["bbox"][0] + o["bbox"][2]))
        nxt = []
        for i in range(0, n, s * max_entries):
            sl = level[i:i + s * max_entries]
            sl.sort(key=lambda o: 0.5 * (o["bbox"][1] + o["bbox"][3]))
            for j in range(0, len(sl), max_entries):
                grp = sl[j:j + max_entries]
                nxt.append({"bbox": ub(grp), "leaf": False, "children": grp})
        level = nxt
    return level[0] if len(level) == 1 else {"bbox": ub(level), "leaf": False, "children": level}


def package_rtree_viewer(bdot, relief, buildings, transport, vegetation, water, furniture, gml_mb, gml_gz_mb):
    os.makedirs(TILES_DIR, exist_ok=True)
    for fn in os.listdir(TILES_DIR):
        os.remove(os.path.join(TILES_DIR, fn))

    build_id = str(int(time.time()))

    # Reshape face arrays
    b_wall_tris = buildings["wall_pos"].reshape(-1, 3, 3)
    b_wall_ids = buildings["wall_ids"]
    b_roof_tris = buildings["roof_pos"].reshape(-1, 3, 3)
    b_roof_ids = buildings["roof_ids"]

    r_tris = transport["road_pos"].reshape(-1, 3, 3)
    r_ids = transport["road_ids"]
    r_cc = transport["road_cc"]
    bus_tris = transport["bus_pos"].reshape(-1, 3, 3)
    bus_ids = transport["bus_ids"]
    lm_segs = transport["lane_mark_pos"].reshape(-1, 2, 3)

    i_tris = transport["inter_pos"].reshape(-1, 3, 3)
    i_ids = transport["inter_ids"]

    tr_tris = transport["tram_pos"].reshape(-1, 3, 3)
    tr_ids = transport["tram_ids"]
    rail_tris = transport["rail_pos"].reshape(-1, 3, 3)
    sl_segs = transport["sleeper_pos"].reshape(-1, 2, 3)

    ptkm_tris = transport["ptkm_pos"].reshape(-1, 3, 3)
    med_tris = transport["median_pos"].reshape(-1, 3, 3)
    foot_tris = transport["foot_pos"].reshape(-1, 3, 3)
    cycle_tris = transport["cycle_pos"].reshape(-1, 3, 3)

    w_tris = water["water_pos"].reshape(-1, 3, 3)
    w_ids = water["water_ids"]

    n_b = len(buildings["records"])
    n_r = len(transport["road_meta"])
    n_bus = len(transport["bus_meta"])
    n_i = len(transport["inter_meta"])
    n_tr = len(transport["track_records"])
    n_w = len(water["records"])

    b_aabbs = _compute_aabbs(buildings["wall_pos"], b_wall_ids, n_b)
    r_aabbs = _compute_aabbs(transport["road_pos"], r_ids, n_r)
    bus_aabbs = _compute_aabbs(transport["bus_pos"], bus_ids, n_bus)
    i_aabbs = _compute_aabbs(transport["inter_pos"], i_ids, n_i)
    tr_aabbs = _compute_aabbs(transport["tram_pos"], tr_ids, n_tr)
    w_aabbs = _compute_aabbs(water["water_pos"], w_ids, n_w)

    # 36 STR tiles partitioned by building density
    b_cx = 0.5 * (b_aabbs[:, 0] + b_aabbs[:, 2])
    b_cz = 0.5 * (b_aabbs[:, 1] + b_aabbs[:, 3])
    b_tile, num_tiles = _str_partition(b_cx, b_cz, 36)

    tile_cx = np.array([b_cx[b_tile == t].mean() for t in range(num_tiles)], dtype=np.float32)
    tile_cz = np.array([b_cz[b_tile == t].mean() for t in range(num_tiles)], dtype=np.float32)

    def nearest_tile(cx, cz):
        if len(cx) == 0:
            return np.zeros((0,), dtype=np.int32)
        dx = cx[:, None] - tile_cx[None, :]
        dz = cz[:, None] - tile_cz[None, :]
        return np.argmin(dx * dx + dz * dz, axis=1).astype(np.int32)

    def assign_prims(prims):
        if len(prims) == 0:
            return np.zeros((0,), dtype=np.int32)
        c = prims.mean(axis=1)
        return nearest_tile(c[:, 0], c[:, 2])

    r_tile = nearest_tile(0.5 * (r_aabbs[:, 0] + r_aabbs[:, 2]), 0.5 * (r_aabbs[:, 1] + r_aabbs[:, 3]))
    bus_tile = nearest_tile(0.5 * (bus_aabbs[:, 0] + bus_aabbs[:, 2]), 0.5 * (bus_aabbs[:, 1] + bus_aabbs[:, 3])) if n_bus > 0 else np.zeros((0,), dtype=np.int32)
    i_tile = nearest_tile(0.5 * (i_aabbs[:, 0] + i_aabbs[:, 2]), 0.5 * (i_aabbs[:, 1] + i_aabbs[:, 3]))
    tr_tile = nearest_tile(0.5 * (tr_aabbs[:, 0] + tr_aabbs[:, 2]), 0.5 * (tr_aabbs[:, 1] + tr_aabbs[:, 3]))

    ptkm_t = assign_prims(ptkm_tris)
    med_t = assign_prims(med_tris)
    foot_t = assign_prims(foot_tris)
    cycle_t = assign_prims(cycle_tris)
    lm_t = assign_prims(lm_segs)
    rail_t = assign_prims(rail_tris)
    sl_t = assign_prims(sl_segs)

    wall_ft = b_tile[b_wall_ids]
    roof_ft = b_tile[b_roof_ids]
    road_ft = r_tile[r_ids]
    bus_ft = bus_tile[bus_ids] if len(bus_ids) > 0 else np.zeros((0,), dtype=np.int32)
    inter_ft = i_tile[i_ids]
    tram_ft = tr_tile[tr_ids]

    # Compact metadata tables
    b_compact = [
        [b["id"], b["name"], b["cat_i"], b["fn"], b["st"], b["h"], b["zg"], b["zr"], b["h_src"], b["area"], b["osiedle"], b["egib"], b["ce"], b["cn"], b.get("pois", "")]
        for b in buildings["records"]
    ]
    r_compact = [
        [
            r["id"], r["name"], r["klasa"], r["cc"], r["w"], r["mat"], r["lanes"], r["bus"],
            r["oneway"], r["spd"], r["bver"], r["oid"], r["ots"], r["onew"], r["oapp"], r["tr"], r["turn"],
            r.get("ov_id", ""), r.get("ov_lrs", ""), r.get("ov_spd", ""),
            r.get("ov_surf", ""), r.get("ov_acc", ""), r.get("ov_cls", ""), r.get("ov_usage", ""),
        ]
        for r in transport["road_meta"]
    ]
    bus_compact = [
        [b["id"], b["name"], b["street"], b["w"], b["bus_tag"], b["spd"], b["mat"], b["ov_id"], b["ov_lrs"], b["dir"]]
        for b in transport["bus_meta"]
    ]
    i_compact = [
        [
            i["id"], i["name"], i["deg"], i["ce"], i["cn"],
            i.get("ov_id", ""), i.get("ov_dist", -1), i.get("ov_prohib", 0), i.get("ov_rel", ""),
        ]
        for i in transport["inter_meta"]
    ]
    tr_compact = [[t["id"], t["name"], t["rw_type"], t["src"], t["osm_id"], t["ver"]] for t in transport["track_records"]]
    w_compact = [[w["id"], w["name"], w["kind"], w["zw"]] for w in water["records"]]

    # Write 36 STR leaf tiles
    tile_entries = []
    max_leaf_kb = 0.0
    for t in range(num_tiles):
        b_orig = np.where(b_tile == t)[0]
        r_orig = np.where(r_tile == t)[0]
        bus_orig = np.where(bus_tile == t)[0]
        i_orig = np.where(i_tile == t)[0]
        tr_orig = np.where(tr_tile == t)[0]

        b_rm = np.full(n_b, -1, dtype=np.int32); b_rm[b_orig] = np.arange(len(b_orig), dtype=np.int32)
        r_rm = np.full(n_r, -1, dtype=np.int32); r_rm[r_orig] = np.arange(len(r_orig), dtype=np.int32)
        bus_rm = np.full(n_bus, -1, dtype=np.int32); bus_rm[bus_orig] = np.arange(len(bus_orig), dtype=np.int32)
        i_rm = np.full(n_i, -1, dtype=np.int32); i_rm[i_orig] = np.arange(len(i_orig), dtype=np.int32)
        tr_rm = np.full(n_tr, -1, dtype=np.int32); tr_rm[tr_orig] = np.arange(len(tr_orig), dtype=np.int32)

        wm, rm, rdm, busm, im, trm = wall_ft == t, roof_ft == t, road_ft == t, bus_ft == t, inter_ft == t, tram_ft == t
        t_b_aabb, t_r_aabb, t_bus_aabb, t_i_aabb, t_tr_aabb = b_aabbs[b_orig], r_aabbs[r_orig], bus_aabbs[bus_orig], i_aabbs[i_orig], tr_aabbs[tr_orig]
        all_a = [a for a in (t_b_aabb, t_r_aabb, t_bus_aabb, t_i_aabb, t_tr_aabb) if len(a) > 0]
        cat_a = np.concatenate(all_a, axis=0)
        tbbox = [round(float(cat_a[:, 0].min()), 1), round(float(cat_a[:, 1].min()), 1), round(float(cat_a[:, 2].max()), 1), round(float(cat_a[:, 3].max()), 1)]

        pk = BinaryPacker()
        pk.add("wall_pos", b_wall_tris[wm].reshape(-1, 3))
        pk.add("wall_ids", b_rm[b_wall_ids[wm]].astype(np.uint16))
        pk.add("roof_pos", b_roof_tris[rm].reshape(-1, 3))
        pk.add("roof_ids", b_rm[b_roof_ids[rm]].astype(np.uint16))
        pk.add("road_pos", r_tris[rdm].reshape(-1, 3))
        pk.add("road_ids", r_rm[r_ids[rdm]].astype(np.uint16))
        pk.add("road_cc", r_cc[rdm].astype(np.uint8))
        pk.add("bus_pos", bus_tris[busm].reshape(-1, 3) if len(bus_tris) > 0 else np.zeros((0, 3), dtype=np.float32))
        pk.add("bus_ids", bus_rm[bus_ids[busm]].astype(np.uint16) if len(bus_ids) > 0 else np.zeros((0,), dtype=np.uint16))
        pk.add("lane_mark_pos", lm_segs[lm_t == t].reshape(-1, 3))
        pk.add("inter_pos", i_tris[im].reshape(-1, 3))
        pk.add("inter_ids", i_rm[i_ids[im]].astype(np.uint16))
        pk.add("tram_pos", tr_tris[trm].reshape(-1, 3))
        pk.add("tram_ids", tr_rm[tr_ids[trm]].astype(np.uint16))
        pk.add("rail_tri_pos", rail_tris[rail_t == t].reshape(-1, 3))
        pk.add("sleeper_pos", sl_segs[sl_t == t].reshape(-1, 3))
        pk.add("ptkm_pos", ptkm_tris[ptkm_t == t].reshape(-1, 3))
        pk.add("median_pos", med_tris[med_t == t].reshape(-1, 3))
        pk.add("foot_pos", foot_tris[foot_t == t].reshape(-1, 3))
        pk.add("cycle_pos", cycle_tris[cycle_t == t].reshape(-1, 3))
        pk.add("b_aabb", t_b_aabb)
        pk.add("r_aabb", t_r_aabb)
        pk.add("bus_aabb", t_bus_aabb)
        pk.add("i_aabb", t_i_aabb)
        pk.add("tr_aabb", t_tr_aabb)

        bin_name, meta_name = f"tile_{t:02d}.bin", f"tile_{t:02d}.json"
        b_sz = pk.write(os.path.join(TILES_DIR, bin_name))
        max_leaf_kb = max(max_leaf_kb, b_sz / 1024.0)

        with open(os.path.join(TILES_DIR, meta_name), "w", encoding="utf-8") as mf:
            json.dump({
                "id": t, "bbox": tbbox, "toc": pk.toc,
                "buildings": [b_compact[int(x)] for x in b_orig],
                "roads": [r_compact[int(x)] for x in r_orig],
                "bus_lanes": [bus_compact[int(x)] for x in bus_orig],
                "intersections": [i_compact[int(x)] for x in i_orig],
                "trams": [tr_compact[int(x)] for x in tr_orig],
            }, mf, ensure_ascii=False, separators=(",", ":"))

        tile_entries.append({
            "id": t, "bin": f"tiles/{bin_name}", "meta": f"tiles/{meta_name}",
            "bbox": tbbox, "kb": round(b_sz / 1024.0, 1),
            "nb": int(len(b_orig)), "nr": int(len(r_orig)),
        })

    # Build overview.bin (terrain + heightfield + border + water + PlantCover + Instanced Trees + arterials + tracks + tall buildings)
    art_mask = (r_cc <= 1) | (r_cc == 5)
    tall_b = np.array([b["st"] >= 6 for b in buildings["records"]], dtype=bool)
    tw_m = tall_b[b_wall_ids]
    tr_m = tall_b[b_roof_ids]

    ov_pk = BinaryPacker()
    ov_pk.add("terrain_pos", relief["terrain_pos"])
    ov_pk.add("terrain_uv", relief["terrain_uv"])
    ov_pk.add("terrain_idx", relief["terrain_idx"])
    ov_pk.add("border_pos", relief["border_pos"])
    ov_pk.add("heightfield", relief["heightfield"])
    ov_pk.add("water_pos", water["water_pos"])
    ov_pk.add("water_ids", w_ids)
    ov_pk.add("water_aabb", w_aabbs)
    ov_pk.add("pc_forest_pos", vegetation["pc_forest_pos"])
    ov_pk.add("pc_park_pos", vegetation["pc_park_pos"])
    ov_pk.add("pc_grass_pos", vegetation["pc_grass_pos"])
    ov_pk.add("tree_inst", vegetation["tree_inst"])
    ov_pk.add("ov_road_pos", r_tris[art_mask].reshape(-1, 3))
    ov_pk.add("ov_road_cc", r_cc[art_mask].astype(np.uint8))
    ov_pk.add("ov_bus_pos", transport["bus_pos"])
    ov_pk.add("ov_tram_pos", transport["tram_pos"])
    ov_pk.add("plat_top_pos", furniture["plat_top_pos"])
    ov_pk.add("plat_top_ids", furniture["plat_top_ids"].astype(np.uint16))
    ov_pk.add("plat_wall_pos", furniture["plat_wall_pos"])
    ov_pk.add("ov_wall_pos", b_wall_tris[tw_m].reshape(-1, 3))
    ov_pk.add("ov_wall_cat", np.array([buildings["records"][i]["cat_i"] for i in b_wall_ids[tw_m]], dtype=np.uint8))
    ov_pk.add("ov_wall_h", np.array([buildings["records"][i]["h"] for i in b_wall_ids[tw_m]], dtype=np.float32))
    ov_pk.add("ov_roof_pos", b_roof_tris[tr_m].reshape(-1, 3))
    ov_pk.add("ov_roof_cat", np.array([buildings["records"][i]["cat_i"] for i in b_roof_ids[tr_m]], dtype=np.uint8))
    ov_pk.add("ov_roof_h", np.array([buildings["records"][i]["h"] for i in b_roof_ids[tr_m]], dtype=np.float32))

    ov_bytes = ov_pk.write(os.path.join(TILES_DIR, "overview.bin"))

    osiedla_cams = [
        {
            "name": o["name"],
            "x": round(o["center"][0] - relief["center_e"], 1),
            "z": round(-(o["center"][1] - relief["center_n"]), 1),
            "e": o["center"][0], "n": o["center"][1],
        }
        for o in sorted(bdot.osiedla, key=lambda x: x["name"])
    ]

    counts = {
        "buildings": len(buildings["records"]),
        "buildings_with_osm_pois": sum(1 for b in buildings["records"] if b.get("pois")),
        "streets": transport["stats"]["streets"],
        "road_segments": transport["stats"]["road_segments"],
        "lane_traffic_spaces": transport["stats"]["lane_traffic_spaces"],
        "turn_lanes": transport["stats"]["turn_lanes"],
        "intersections": transport["stats"]["intersections"],
        "individual_tracks": transport["stats"]["individual_tracks"],
        "independent_osm_tracks": transport["stats"]["independent_osm_tracks"],
        "carved_road_lanes": transport["stats"]["carved_road_lanes"],
        "carved_intersections": transport["stats"]["carved_intersections"],
        "footpaths": transport["stats"]["footpaths"],
        "cycleways": transport["stats"]["cycleways"],
        "ptkm_plazas": transport["stats"]["ptkm_plazas"],
        "green_medians": transport["stats"]["green_medians"],
        "bus_lane_segments": transport["stats"]["bus_lane_segments"],
        "bus_dir_reversed": transport["stats"]["bus_dir_reversed"],
        "osm_enriched_roads": transport["stats"]["osm_enriched_roads"],
        "overture_release": transport["stats"]["overture_release"],
        "overture_matched_roads": transport["stats"]["overture_matched_roads"],
        "overture_lrs_splits": transport["stats"]["overture_lrs_splits"],
        "overture_enriched_paths": transport["stats"]["overture_enriched_paths"],
        "overture_matched_connectors": transport["stats"]["overture_matched_connectors"],
        "overture_prohibited_turn_nodes": transport["stats"]["overture_prohibited_turn_nodes"],
        "plant_covers": vegetation["stats"]["plant_covers"],
        "trees_total": vegetation["stats"]["trees_total"],
        "trees_monuments": vegetation["stats"]["trees_monuments"],
        "trees_coniferous": vegetation["stats"]["trees_coniferous"],
        "waterbodies": len(water["records"]),
        "transit_stops": furniture["stats"]["transit_stops"],
        "osm_platforms": furniture["stats"]["osm_platforms"],
        "osm_tram_platforms": furniture["stats"]["osm_tram_platforms"],
        "stops_on_osm_platform": furniture["stats"]["stops_on_osm_platform"],
        "tram_stops": furniture["stats"]["tram_stops"],
        "bus_stops": furniture["stats"]["bus_stops"],
        "stops_with_shelter": furniture["stats"]["stops_with_shelter"],
        "stops_with_ref": furniture["stats"]["stops_with_ref"],
        "metro_stations": furniture["stats"]["metro_stations_active"],
        "osm_planned_rejected": furniture["stats"]["osm_planned_rejected"],
        "tin_triangles_gml": len(relief["tin_tris_gml"]),
    }

    index_out = {
        "meta": {
            "build_id": build_id,
            "title": "Dzielnica Mokotów (OT_ADMS_A) — Model 3D CityGML 3.0",
            "crs": SRS_NAME,
            "adms_unit": bdot.mokotow_meta,
            "width_m": round(relief["width_m"], 1),
            "height_m": round(relief["height_m"], 1),
            "center_e": round(relief["center_e"], 2),
            "center_n": round(relief["center_n"], 2),
            "z_ref": Z_REF,
            "z_min_terrain": round(relief["z_min_terr"], 2),
            "z_max_terrain": round(relief["z_max_terr"], 2),
            "z_max_scene": round(max(relief["z_max_terr"], buildings["z_max"]), 2),
            "gml_size_mb": gml_mb,
            "gml_gz_mb": gml_gz_mb,
            "tile_count": num_tiles,
            "overview_kb": round(ov_bytes / 1024.0, 1),
            "max_leaf_kb": round(max_leaf_kb, 1),
            "z_hierarchy": {
                "terrain_nmt": 0.0,
                "plant_cover": Z_OFF_PLANTCOVER,
                "ptkm_plazas": Z_OFF_PTKM,
                "green_medians": Z_OFF_MEDIAN,
                "skdr_cycleways": Z_OFF_SKDR_CYCLE,
                "intersections": Z_OFF_INTERSECTION,
                "skjz_roads_lanes": Z_OFF_SKJZ_ROAD,
                "bus_lanes": Z_OFF_BUS_LANE,
                "sktr_tracks": Z_OFF_SKTR_TRACK,
            },
            "counts": counts,
        },
        "heightfield": relief["hf_meta"],
        "overview_toc": ov_pk.toc,
        "rtree": _build_str_rtree(tile_entries, max_entries=6),
        "tiles": tile_entries,
        "osiedla": osiedla_cams,
        "water": w_compact,
        "platforms": [
            [p["id"], p["name"], p["mode"], p["ref"], p["surface"], p["tactile_paving"], p["lit"], p["area"], p["z0"], p["z1"], p["e"], p["n"], p["osm_id"]]
            for p in furniture.get("platforms", [])
        ],
        "stops": furniture["stops"],
        "metro": furniture["metro"],
        "trees_meta": [
            [t["id"], t["name"], t["species"], 1 if t["monument"] else 0, t["h"], t["crown"], t["h_src"], t["e"], t["n"], t["z"]]
            for t in vegetation["tree_records"]
        ],
    }

    idx_path = os.path.join(TILES_DIR, "rtree_index.json")
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(index_out, f, ensure_ascii=False, separators=(",", ":"))

    return {
        "overview_mb": round(ov_bytes / (1024 * 1024), 2),
        "max_leaf_mb": round(max_leaf_kb / 1024.0, 2),
        "index_kb": round(os.path.getsize(idx_path) / 1024.0, 1),
        "counts": counts,
    }
