"""
Fetch Overture Maps Transportation (`type=segment` + `type=connector`) for Mokotow (OT_ADMS_A)
via DuckDB (`httpfs` + `spatial`) directly from Amazon S3 GeoParquet, clip strictly to the
OT_ADMS_A polygon, reproject WGS84 (EPSG:4326) -> PUWG 1992 (EPSG:2180), and save local
Parquet cache to `data/cache/overture_mokotow_transport.parquet`.
"""
import json
import os
import sys
import urllib.request

import duckdb
from shapely import wkb as shp_wkb
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import transform

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from pipeline.config import CACHE_DIR, OVERTURE_PARQUET
from pipeline.geo_utils import epsg2180_to_wgs84, wgs84_to_2180
from pipeline.sources.bdot10k import BDOT10kSource


def discover_latest_release():
    """Query Overture STAC catalog for the newest published release folder."""
    try:
        req = urllib.request.Request(
            "https://stac.overturemaps.org/catalog.json",
            headers={"User-Agent": "cityGML-MBRT/1.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            cat = json.loads(resp.read().decode("utf-8"))
        if cat.get("latest"):
            return str(cat["latest"])
        rels = []
        for lk in cat.get("links", []):
            if lk.get("rel") == "child":
                parts = [p for p in lk.get("href", "").split("/") if len(p) >= 10 and p.startswith("20")]
                rels.extend(parts)
        if rels:
            rels.sort()
            return rels[-1]
    except Exception as exc:
        print(f"STAC lookup warning ({exc}); falling back to known release.")
    return "2026-12-16.0"


def _reproject_4326_to_2180(geom_4326):
    def _fn(x, y, z=None):
        e, n = wgs84_to_2180(y, x)
        return (e, n) if z is None else (e, n, z)
    return transform(_fn, geom_4326)


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    bdot = BDOT10kSource()
    e_min, n_min, e_max, n_max = bdot.mokotow_poly.bounds
    # Compute tight WGS84 bounding box covering Mokotow OT_ADMS_A with small safety pad
    corners_wgs = [
        epsg2180_to_wgs84(e_min - 50.0, n_min - 50.0),
        epsg2180_to_wgs84(e_max + 50.0, n_min - 50.0),
        epsg2180_to_wgs84(e_max + 50.0, n_max + 50.0),
        epsg2180_to_wgs84(e_min - 50.0, n_max + 50.0),
    ]
    min_lat = min(c[0] for c in corners_wgs)
    max_lat = max(c[0] for c in corners_wgs)
    min_lon = min(c[1] for c in corners_wgs)
    max_lon = max(c[1] for c in corners_wgs)
    print(f"Mokotow OT_ADMS_A WGS84 bbox: lon [{min_lon:.5f}, {max_lon:.5f}], lat [{min_lat:.5f}, {max_lat:.5f}]", flush=True)

    release = discover_latest_release()
    print(f"Overture Maps latest release: {release}", flush=True)

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("SET s3_region='us-west-2';")

    seg_url = f"s3://overturemaps-us-west-2/release/{release}/theme=transportation/type=segment/*"
    conn_url = f"s3://overturemaps-us-west-2/release/{release}/theme=transportation/type=connector/*"

    # Inspect live schema of type=segment so we capture every available LRS attribute column cleanly!
    desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{seg_url}', filename=false, hive_partitioning=1) LIMIT 0").fetchall()
    seg_cols = {row[0] for row in desc}
    print(f"Overture segment columns ({len(seg_cols)}): {sorted(seg_cols)}", flush=True)

    def opt_json(col_name):
        return f"to_json({col_name})" if col_name in seg_cols else "NULL"

    # Pull all segments intersecting Mokotow WGS84 bbox (Parquet bbox pushdown!)
    seg_sql = f"""
        SELECT
            id,
            version,
            subtype,
            class,
            {'subclass' if 'subclass' in seg_cols else 'NULL'} AS subclass,
            {'names.primary' if 'names' in seg_cols else 'NULL'} AS primary_name,
            {opt_json('connectors')} AS connectors_json,
            {opt_json('road_surface')} AS road_surface_json,
            {opt_json('road_flags')} AS road_flags_json,
            {opt_json('speed_limits')} AS speed_limits_json,
            {opt_json('access_restrictions')} AS access_restrictions_json,
            {opt_json('width_rules')} AS width_rules_json,
            {opt_json('prohibited_transitions')} AS prohibited_transitions_json,
            {opt_json('lanes')} AS lanes_json,
            {opt_json('subclass_rules')} AS subclass_rules_json,
            {opt_json('level_rules')} AS level_rules_json,
            ST_AsWKB(geometry) AS geom_wkb
        FROM read_parquet('{seg_url}', filename=false, hive_partitioning=1)
        WHERE bbox.xmin <= {max_lon} AND bbox.xmax >= {min_lon}
          AND bbox.ymin <= {max_lat} AND bbox.ymax >= {min_lat}
    """
    print("Querying Overture type=segment from S3 ...", flush=True)
    raw_segs = con.execute(seg_sql).fetchall()
    print(f"  Fetched {len(raw_segs)} raw segments in bbox.", flush=True)

    conn_sql = f"""
        SELECT
            id,
            version,
            ST_AsWKB(geometry) AS geom_wkb
        FROM read_parquet('{conn_url}', filename=false, hive_partitioning=1)
        WHERE bbox.xmin <= {max_lon} AND bbox.xmax >= {min_lon}
          AND bbox.ymin <= {max_lat} AND bbox.ymax >= {min_lat}
    """
    print("Querying Overture type=connector from S3 ...", flush=True)
    raw_conns = con.execute(conn_sql).fetchall()
    print(f"  Fetched {len(raw_conns)} raw connectors in bbox.", flush=True)

    # Reproject EPSG:4326 -> EPSG:2180 and filter strictly to Mokotow OT_ADMS_A polygon!
    mok_buf = bdot.mokotow_poly.buffer(15.0)
    rows_out = []
    seg_kept, conn_kept = 0, 0
    lrs_lanes_cnt, lrs_spd_cnt, lrs_surf_cnt, lrs_acc_cnt, lrs_w_cnt, lrs_prohib_cnt = 0, 0, 0, 0, 0, 0

    for row in raw_segs:
        (
            oid, ver, subtype, cls, subcls, pname,
            conns_j, surf_j, flags_j, spd_j, acc_j, w_j, prohib_j, lanes_j, subcls_r_j, lvl_j, wkb_bytes
        ) = row
        if not wkb_bytes:
            continue
        g4326 = shp_wkb.loads(bytes(wkb_bytes))
        g2180 = _reproject_4326_to_2180(g4326)
        if not mok_buf.intersects(g2180):
            continue
        if lanes_j and lanes_j != "null":
            lrs_lanes_cnt += 1
        if spd_j and spd_j != "null":
            lrs_spd_cnt += 1
        if surf_j and surf_j != "null":
            lrs_surf_cnt += 1
        if acc_j and acc_j != "null":
            lrs_acc_cnt += 1
        if w_j and w_j != "null":
            lrs_w_cnt += 1
        if prohib_j and prohib_j != "null":
            lrs_prohib_cnt += 1

        rows_out.append((
            oid, "segment", release, int(ver or 0),
            subtype or "", cls or "", subcls or "", pname or "",
            conns_j, surf_j, flags_j, spd_j, acc_j, w_j, prohib_j, lanes_j, subcls_r_j, lvl_j,
            shp_wkb.dumps(g2180),
        ))
        seg_kept += 1

    for oid, ver, wkb_bytes in raw_conns:
        if not wkb_bytes:
            continue
        g4326 = shp_wkb.loads(bytes(wkb_bytes))
        g2180 = _reproject_4326_to_2180(g4326)
        if not mok_buf.intersects(g2180):
            continue
        rows_out.append((
            oid, "connector", release, int(ver or 0),
            "connector", "", "", "",
            None, None, None, None, None, None, None, None, None, None,
            shp_wkb.dumps(g2180),
        ))
        conn_kept += 1

    # Write unified EPSG:2180 Parquet cache via DuckDB!
    con.execute("""
        CREATE TABLE overture_cache (
            id VARCHAR,
            feature_type VARCHAR,
            release VARCHAR,
            version INTEGER,
            subtype VARCHAR,
            class VARCHAR,
            subclass VARCHAR,
            primary_name VARCHAR,
            connectors_json VARCHAR,
            road_surface_json VARCHAR,
            road_flags_json VARCHAR,
            speed_limits_json VARCHAR,
            access_restrictions_json VARCHAR,
            width_rules_json VARCHAR,
            prohibited_transitions_json VARCHAR,
            lanes_json VARCHAR,
            subclass_rules_json VARCHAR,
            level_rules_json VARCHAR,
            geom_2180_wkb BLOB
        )
    """)
    con.executemany(
        "INSERT INTO overture_cache VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows_out,
    )
    out_posix = OVERTURE_PARQUET.replace("\\", "/")
    con.execute(f"COPY overture_cache TO '{out_posix}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    sz_mb = os.path.getsize(OVERTURE_PARQUET) / (1024 * 1024)
    print(
        f"Saved {OVERTURE_PARQUET} ({sz_mb:.2f} MB) | release={release} | "
        f"segments={seg_kept}, connectors={conn_kept} | "
        f"with lanes={lrs_lanes_cnt}, speed_limits={lrs_spd_cnt}, surface={lrs_surf_cnt}, "
        f"access={lrs_acc_cnt}, width={lrs_w_cnt}, prohibited_transitions={lrs_prohib_cnt}",
        flush=True,
    )


if __name__ == "__main__":
    main()
