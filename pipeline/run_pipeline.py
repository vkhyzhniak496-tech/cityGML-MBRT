"""
Clean modular orchestrator for the Mokotow OGC CityGML 3.0 pipeline:
  Sources (BDOT10k, GUGiK DEM, OpenStreetMap filtered)
    -> Layers (Relief, Buildings, Transportation, Vegetation, Water, CityFurniture)
    -> Writers (OGC CityGML 3.0 GML + .gml.gz, STR R-Tree binary tiles for GitHub Pages)
"""
import json
import time

from pipeline.geo_utils import log
from pipeline.layers.buildings import build_buildings_layer
from pipeline.layers.city_furniture import build_city_furniture_layer
from pipeline.layers.relief import build_relief_layer
from pipeline.layers.transportation import build_transportation_layer
from pipeline.layers.vegetation import build_vegetation_layer
from pipeline.layers.water import build_water_layer
from pipeline.sources.bdot10k import BDOT10kSource
from pipeline.sources.gugik_dem import GUGiKDEMSource
from pipeline.sources.osm_source import OSMSource
from pipeline.sources.overture_source import OvertureSource
from pipeline.writers.gml_writer import write_citygml3
from pipeline.writers.rtree_packager import package_rtree_viewer


def main():
    t0 = time.time()
    log("=== 1. Initializing Data Sources (BDOT10k, GUGiK DEM, OpenStreetMap, Overture Maps) ===")
    bdot = BDOT10kSource()
    dem = GUGiKDEMSource()
    osm = OSMSource()
    overture = OvertureSource()
    log(
        f"   BDOT10k: Mokotów ({bdot.mokotow_meta['area_km2']} km^2, {len(bdot.osiedla)} osiedla) | "
        f"OSM: {len(osm.roads)} roads, {len(osm.rails)} rail tracks, {len(osm.cycleways)} cycleways, "
        f"{len(osm.stops)} stops, {len(osm.metro_stations)} active Metro M1 "
        f"(rejected {osm.rejected_planned_count} proposed/construction features!) | "
        f"Overture ({overture.release}): {len(overture.road_segments)} roads, "
        f"{len(overture.path_segments)} paths, {len(overture.connectors)} connectors"
    )

    log("=== 2. Building dem:ReliefFeature (NMT + Escarpment) ===")
    relief = build_relief_layer(bdot, dem)
    ce, cn = relief["center_e"], relief["center_n"]
    log(f"   NMT: {relief['z_min_terr']:.2f} .. {relief['z_max_terr']:.2f} m n.p.m.")

    log("=== 3. Building bldg:Building (BDOT10k OT_BUBD_A Master) ===")
    buildings = build_buildings_layer(bdot, dem, osm, ce, cn)
    log(f"   Buildings: {len(buildings['records'])} (max Z={buildings['z_max']:.1f} m)")

    log("=== 4. Building tran:Transportation (BDOT10k Master + Overture LRS/Connectors + OSM tracks) ===")
    transport = build_transportation_layer(bdot, dem, osm, ce, cn, overture=overture)
    log("   Transportation stats: " + json.dumps(transport["stats"], ensure_ascii=False))

    log("=== 5. Building veg:Vegetation (OT_OIPR_P trees/monuments + OT_PTLZ/PTTR/PTUT PlantCover) ===")
    vegetation = build_vegetation_layer(bdot, dem, ce, cn)
    log("   Vegetation stats: " + json.dumps(vegetation["stats"], ensure_ascii=False))

    log("=== 6. Building wtr:WaterBody (OT_PTWP_A) ===")
    water = build_water_layer(bdot, dem, ce, cn)
    log(f"   WaterBodies: {len(water['records'])}")

    log("=== 7. Building frn:CityFurniture (azimuth-oriented LoD2 bus/tram shelters + M1 Metro) ===")
    furniture = build_city_furniture_layer(bdot, dem, osm, transport, ce, cn)
    log("   CityFurniture stats: " + json.dumps(furniture["stats"], ensure_ascii=False))

    log("=== 8. Writing OGC CityGML 3.0 GML + .gml.gz ===")
    gml_mb, gml_gz_mb = write_citygml3(bdot, dem, relief, buildings, transport, vegetation, water, furniture)
    log(f"   CityGML 3.0 saved: {gml_mb} MB (compressed .gml.gz: {gml_gz_mb} MB)")

    log("=== 9. Packaging 36 STR R-Tree Tiles + overview.bin for GitHub Pages ===")
    pkg = package_rtree_viewer(bdot, relief, buildings, transport, vegetation, water, furniture, gml_mb, gml_gz_mb)
    log(
        f"   Packaged in {time.time() - t0:.1f}s -> overview.bin: {pkg['overview_mb']} MB, "
        f"max leaf tile: {pkg['max_leaf_mb']} MB, rtree_index.json: {pkg['index_kb']} KB"
    )
    log("FINAL COUNTS: " + json.dumps(pkg["counts"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
