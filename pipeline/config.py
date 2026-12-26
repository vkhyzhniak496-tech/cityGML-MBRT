"""Global configuration, paths, CRS, and rigid Z-offset hierarchy for Mokotow CityGML 3.0."""
import datetime
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")
EXT_DIR = os.path.join(DATA_DIR, "external")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
OUT_DIR = os.path.join(ROOT_DIR, "output")
VIEWER_DIR = os.path.join(ROOT_DIR, "viewer")
TILES_DIR = os.path.join(VIEWER_DIR, "tiles")
VIEWER_DATA_DIR = os.path.join(VIEWER_DIR, "data")

BDOT_ZIP = os.path.join(DATA_DIR, "1465_GML.zip")
NMT_FULL_ASC = os.path.join(EXT_DIR, "nmt_mokotow_full.asc")
NMT_HI_ASC = os.path.join(EXT_DIR, "nmt_mokotow_corridor.asc")
NMPT_HI_ASC = os.path.join(EXT_DIR, "nmpt_mokotow_corridor.asc")
ORTHO_FULL_JPG = os.path.join(EXT_DIR, "ortho_mokotow_full.jpg")
OSM_MAIN_JSON = os.path.join(EXT_DIR, "osm_mokotow_full_meta.json")
OSM_STOPS_CYCLE_JSON = os.path.join(EXT_DIR, "osm_mokotow_stops_cycle.json")
OSM_FOOT_PLATFORMS_JSON = os.path.join(EXT_DIR, "osm_mokotow_foot_platforms.json")
OVERTURE_PARQUET = os.path.join(CACHE_DIR, "overture_mokotow_transport.parquet")
GML_OUTPUT_PATH = os.path.join(OUT_DIR, "warszawa_mokotow_citygml3.gml")
GML_GZ_OUTPUT_PATH = os.path.join(VIEWER_DATA_DIR, "warszawa_mokotow_citygml3.gml.gz")

# Rigid Z-offset hierarchy relative to NMT (anti-Z-fighting)
Z_OFF_TERRAIN = 0.00
Z_OFF_PLANTCOVER = 0.015
Z_OFF_PTKM = 0.03
Z_OFF_MEDIAN = 0.036
Z_OFF_SKDR_CYCLE = 0.045
Z_OFF_INTERSECTION = 0.058
Z_OFF_SKJZ_ROAD = 0.06
Z_OFF_BUS_LANE = 0.062
Z_OFF_LANE_MARK = 0.072
Z_OFF_SKTR_TRACK = 0.09
Z_OFF_SLEEPERS = 0.105
Z_OFF_RAILS = 0.12
Z_OFF_PLATFORM = 0.15
Z_OFF_PLATFORM_BASE = 0.09
Z_OFF_PLATFORM_HEIGHT = 0.30
Z_OFF_PLATFORM_TOP = Z_OFF_PLATFORM_BASE + Z_OFF_PLATFORM_HEIGHT

Z_REF = 80.0
SRS_NAME = "urn:ogc:def:crs,crs:EPSG::2180,crs:EPSG::9651"
GML_NS = "http://www.opengis.net/gml/3.2"
OT_NS = "urn:gugik:specyfikacje:gmlas:bazaDanychObiektowTopograficznych10k:2.0"
NS = {"gml": GML_NS, "ot": OT_NS}
CREATION_DATE = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
