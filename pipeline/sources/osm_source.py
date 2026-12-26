"""
OpenStreetMap data source loader with:
  - Strict exclusion of ALL planned / under-construction features (`proposed=*`, `construction=*`,
    `subway=proposed`, `railway=proposed|construction`, `highway=proposed|construction`).
  - STRtree spatial indexes for:
      * road attribute dictionary (lanes, lanes:forward/backward, bus:lanes, cycleway, turn:lanes, timestamp)
      * individual rail/tram/subway track centerlines (`railway=tram|rail|subway`)
      * dedicated cycleways (`highway=cycleway`)
      * transit stops & shelters (`name`, `ref`, `network`, `public_transport`, `shelter`)
      * real operating Metro M1 stations
      * named buildings (attribute dictionary only)
"""
import json
import os

from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from pipeline.config import OSM_FOOT_PLATFORMS_JSON, OSM_MAIN_JSON, OSM_STOPS_CYCLE_JSON
from pipeline.geo_utils import parse_iso_dt, wgs84_to_2180


def is_planned_or_construction(tags):
    """Strictly reject any proposed/planned/under-construction/disused/abandoned/razed OSM feature."""
    if not tags:
        return False
    bad_keys = (
        "proposed", "construction", "disused", "abandoned", "razed", "demolished",
        "proposed:railway", "construction:railway", "disused:railway", "abandoned:railway", "razed:railway",
    )
    if any(k in tags for k in bad_keys):
        return True
    bad_vals = ("proposed", "construction", "abandoned", "disused", "razed", "demolished")
    if tags.get("subway") in bad_vals:
        return True
    if tags.get("railway") in bad_vals:
        return True
    if tags.get("highway") in bad_vals:
        return True
    if tags.get("station") in bad_vals:
        return True
    if tags.get("public_transport") in bad_vals:
        return True
    return False


class OSMSource:
    def __init__(self, main_path=OSM_MAIN_JSON, stops_path=OSM_STOPS_CYCLE_JSON, foot_plat_path=OSM_FOOT_PLATFORMS_JSON):
        self.roads = []
        self.rails = []
        self.cycleways = []
        self.footways = []
        self.platform_polys = []
        self.buildings = []
        self.pois = []
        self.stops = []
        self.metro_stations = []
        self.rejected_planned_count = 0

        self._load_file(main_path)
        if os.path.exists(stops_path):
            self._load_file(stops_path)
        if os.path.exists(foot_plat_path):
            self._load_file(foot_plat_path)

        self.road_tree = STRtree([r["geom"] for r in self.roads]) if self.roads else None
        self.rail_tree = STRtree([r["geom"] for r in self.rails]) if self.rails else None
        self.bldg_tree = STRtree([b["geom"] for b in self.buildings]) if self.buildings else None
        self.poi_tree = STRtree([p["geom"] for p in self.pois]) if self.pois else None
        self.stop_tree = STRtree([s["geom"] for s in self.stops]) if self.stops else None

    def _load_file(self, path):
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            osm = json.load(f)

        nodes = {}
        seen_stop_ids = {s["osm_id"] for s in self.stops}
        seen_metro_ids = {m["osm_id"] for m in self.metro_stations}
        seen_poi_ids = {p["osm_id"] for p in self.pois}
        seen_way_ids = {
            "road": {r["osm_id"] for r in self.roads},
            "rail": {r["osm_id"] for r in self.rails},
            "cycle": {c["osm_id"] for c in self.cycleways},
            "foot": {fw["osm_id"] for fw in self.footways},
            "plat_poly": {pp["osm_id"] for pp in self.platform_polys},
            "bldg": {b["osm_id"] for b in self.buildings},
        }

        for el in osm.get("elements", []):
            if el["type"] != "node":
                continue
            e, n = wgs84_to_2180(el["lat"], el["lon"])
            nodes[el["id"]] = (e, n)
            tags = el.get("tags", {})
            if not tags:
                continue
            if is_planned_or_construction(tags):
                self.rejected_planned_count += 1
                continue

            nid = f"node/{el['id']}"
            # Real operating Metro M1 stations only!
            if tags.get("station") == "subway" and tags.get("railway") == "station" and tags.get("name"):
                if nid not in seen_metro_ids:
                    seen_metro_ids.add(nid)
                    self.metro_stations.append({
                        "osm_id": nid, "e": e, "n": n, "geom": Point(e, n),
                        "name": tags["name"], "tags": tags, "timestamp": el.get("timestamp", ""),
                    })

            # Real operating bus/tram stops & platforms (Master source for ZTM CityFurniture!)
            if (
                tags.get("highway") == "bus_stop"
                or tags.get("railway") == "tram_stop"
                or tags.get("public_transport") == "platform"
            ):
                if nid not in seen_stop_ids:
                    seen_stop_ids.add(nid)
                    self.stops.append({
                        "osm_id": nid, "e": e, "n": n, "geom": Point(e, n),
                        "tags": tags, "timestamp": el.get("timestamp", ""),
                    })

            # Ground-floor / building POIs (amenity, shop, office)
            for pk in ("amenity", "shop", "office"):
                if tags.get(pk) and nid not in seen_poi_ids:
                    seen_poi_ids.add(nid)
                    self.pois.append({
                        "osm_id": nid, "geom": Point(e, n), "kind": pk,
                        "value": tags[pk], "name": tags.get("name", ""),
                    })
                    break

        for el in osm.get("elements", []):
            if el["type"] != "way":
                continue
            tags = el.get("tags", {})
            if not tags:
                continue
            if is_planned_or_construction(tags):
                self.rejected_planned_count += 1
                continue
            pts = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
            if len(pts) < 2:
                continue

            wid = f"way/{el['id']}"
            rec_base = {
                "osm_id": wid,
                "timestamp": el.get("timestamp", ""),
                "dt": parse_iso_dt(el.get("timestamp", "")),
                "tags": tags,
            }

            hw = tags.get("highway", "")
            is_crossing = tags.get("footway") == "crossing" or tags.get("cycleway") == "crossing"
            is_underground = (
                tags.get("tunnel") == "yes"
                or tags.get("indoor") == "yes"
                or str(tags.get("layer", "")).startswith("-")
                or tags.get("subway") == "yes"
            )
            bic_ok = tags.get("bicycle") in ("yes", "designated")

            if not is_crossing and not is_underground:
                if (hw == "cycleway" or (hw in ("path", "footway") and bic_ok)) and wid not in seen_way_ids["cycle"]:
                    seen_way_ids["cycle"].add(wid)
                    self.cycleways.append(dict(rec_base, geom=LineString(pts)))
                elif hw in ("footway", "path") and wid not in seen_way_ids["foot"]:
                    seen_way_ids["foot"].add(wid)
                    self.footways.append(dict(rec_base, geom=LineString(pts)))

            if hw and hw not in ("cycleway", "footway", "path", "steps", "pedestrian", "platform") and wid not in seen_way_ids["road"]:
                seen_way_ids["road"].add(wid)
                self.roads.append(dict(rec_base, geom=LineString(pts)))

            rw = tags.get("railway", "")
            # Active surface tram and rail tracks ONLY (no subway tunnels, no proposed/construction/disused/abandoned/razed)
            if rw in ("tram", "rail") and wid not in seen_way_ids["rail"]:
                seen_way_ids["rail"].add(wid)
                self.rails.append(dict(rec_base, railway_type=rw, geom=LineString(pts)))

            # Closed surface transit platform polygons (`public_transport=platform`, `railway=platform`, `highway=platform`)
            is_plat_tag = (
                tags.get("public_transport") == "platform"
                or tags.get("railway") == "platform"
                or tags.get("highway") == "platform"
            )
            if is_plat_tag and not is_underground and len(pts) >= 4 and pts[0] == pts[-1] and wid not in seen_way_ids["plat_poly"]:
                p_poly = Polygon(pts)
                if not p_poly.is_valid:
                    p_poly = p_poly.buffer(0)
                if not p_poly.is_empty and p_poly.area >= 3.0:
                    seen_way_ids["plat_poly"].add(wid)
                    self.platform_polys.append(dict(rec_base, geom=p_poly))

            # Also capture OSM public_transport=platform ways (linear/area platforms) for ZTM stop clustering
            if (
                tags.get("public_transport") == "platform"
                or tags.get("highway") == "bus_stop"
                or tags.get("railway") == "tram_stop"
            ) and not is_underground and wid not in seen_stop_ids:
                seen_stop_ids.add(wid)
                cg = (Polygon(pts) if len(pts) >= 4 and pts[0] == pts[-1] else LineString(pts)).centroid
                self.stops.append({
                    "osm_id": wid, "e": cg.x, "n": cg.y, "geom": cg,
                    "tags": tags, "timestamp": el.get("timestamp", ""),
                })

            # Ground-floor / building POIs on ways
            for pk in ("amenity", "shop", "office"):
                if tags.get(pk) and wid not in seen_poi_ids:
                    seen_poi_ids.add(wid)
                    cg = LineString(pts).centroid
                    self.pois.append({
                        "osm_id": wid, "geom": cg, "kind": pk,
                        "value": tags[pk], "name": tags.get("name", ""),
                    })
                    break

            if "building" in tags and "name" in tags and len(pts) >= 4 and wid not in seen_way_ids["bldg"]:
                p = Polygon(pts)
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty:
                    seen_way_ids["bldg"].add(wid)
                    self.buildings.append(dict(rec_base, geom=p))
