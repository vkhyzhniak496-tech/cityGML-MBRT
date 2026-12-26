"""
Streaming OGC CityGML 3.0 GML 3.2 writer encoding all 8 thematic modules with strict
XSD element ordering:
  - dem:ReliefFeature / dem:TINRelief
  - bldg:Building (GroundSurface, WallSurface, RoofSurface, lod1Solid, con:height)
  - tran:Road (granularity="lane" TrafficSpaces, tran:Intersection, AuxiliaryTrafficArea green medians)
  - tran:Railway (individual OSM tracks clipped to 15m OT_SKTR_L corridor)
  - tran:Square (OT_PTKM_A with interior holes + OT_PTPL_A)
  - veg:PlantCover (OT_PTLZ_A, OT_PTTR_A, OT_PTUT_A, OT_KUSK_A at Z + 0.015 m)
  - veg:SolitaryVegetationObject (BDOT10k OT_OIPR_P trees & natural monuments)
  - wtr:WaterBody (OT_PTWP_A)
  - frn:CityFurniture (LoD2 oriented bus/tram shelters + platforms + 5 real Metro M1 stations)
"""
import gzip
import math
import os
import shutil
from xml.sax.saxutils import escape as xml_esc

from pipeline.config import (
    CREATION_DATE,
    GML_GZ_OUTPUT_PATH,
    GML_OUTPUT_PATH,
    SRS_NAME,
    Z_OFF_BUS_LANE,
    Z_OFF_INTERSECTION,
    Z_OFF_MEDIAN,
    Z_OFF_PLANTCOVER,
    Z_OFF_PLATFORM,
    Z_OFF_PTKM,
    Z_OFF_SKJZ_ROAD,
    Z_OFF_SKTR_TRACK,
)
from pipeline.geo_utils import orient_ccw_ring


def _fmt3(pts):
    return " ".join(f"{x:.1f} {y:.1f} {z:.2f}" for x, y, z in pts)


def _write_poly(f, pid, ext_3d, holes_3d=None, ind="      "):
    ring = list(ext_3d)
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    f.write(f'{ind}<gml:Polygon gml:id="{pid}" srsName="{SRS_NAME}" srsDimension="3"><gml:exterior><gml:LinearRing><gml:posList>{_fmt3(ring)}</gml:posList></gml:LinearRing></gml:exterior>')
    for h in (holes_3d or []):
        hr = list(h)
        if len(hr) < 3:
            continue
        if hr[0] != hr[-1]:
            hr.append(hr[0])
        f.write(f'<gml:interior><gml:LinearRing><gml:posList>{_fmt3(hr)}</gml:posList></gml:LinearRing></gml:interior>')
    f.write("</gml:Polygon>\n")


def _write_gen(f, attrs, ind="    "):
    for k, v in attrs.items():
        if v is None or str(v).strip() == "":
            continue
        ke = xml_esc(str(k))
        if isinstance(v, bool):
            f.write(f"{ind}<core:genericAttribute><gen:StringAttribute><gen:name>{ke}</gen:name><gen:value>{'true' if v else 'false'}</gen:value></gen:StringAttribute></core:genericAttribute>\n")
        elif isinstance(v, int):
            f.write(f"{ind}<core:genericAttribute><gen:IntAttribute><gen:name>{ke}</gen:name><gen:value>{v}</gen:value></gen:IntAttribute></core:genericAttribute>\n")
        elif isinstance(v, float):
            f.write(f"{ind}<core:genericAttribute><gen:DoubleAttribute><gen:name>{ke}</gen:name><gen:value>{v:.2f}</gen:value></gen:DoubleAttribute></core:genericAttribute>\n")
        else:
            f.write(f"{ind}<core:genericAttribute><gen:StringAttribute><gen:name>{ke}</gen:name><gen:value>{xml_esc(str(v))}</gen:value></gen:StringAttribute></core:genericAttribute>\n")


def _oriented_rect_3d(cx, cy, z, half_l, half_w, rot_y):
    """Build a 3D CCW rectangle centered at (cx, cy, z) rotated parallel to corridor rot_y."""
    # rot_y = atan2(dn, de) => tangent unit vector is (cos(rot_y), sin(rot_y)) in (E, N)!
    tx, ty = math.cos(rot_y), math.sin(rot_y)
    nx, ny = -ty, tx
    corners = [
        (cx - tx * half_l - nx * half_w, cy - ty * half_l - ny * half_w, z),
        (cx + tx * half_l - nx * half_w, cy + ty * half_l - ny * half_w, z),
        (cx + tx * half_l + nx * half_w, cy + ty * half_l + ny * half_w, z),
        (cx - tx * half_l + nx * half_w, cy - ty * half_l + ny * half_w, z),
    ]
    return corners


def write_citygml3(bdot, dem, relief, buildings, transport, vegetation, water, furniture):
    e_min, n_min, e_max, n_max = bdot.mokotow_poly.bounds
    z_min_terr = relief["z_min_terr"]
    z_max_all = max(relief["z_max_terr"], buildings["z_max"])

    os.makedirs(os.path.dirname(GML_OUTPUT_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(GML_GZ_OUTPUT_PATH), exist_ok=True)

    with open(GML_OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(
            '<core:CityModel gml:id="Warszawa_Mokotow_FullDistrict_CityGML3"\n'
            '  xmlns:core="http://www.opengis.net/citygml/3.0"\n'
            '  xmlns:bldg="http://www.opengis.net/citygml/building/3.0"\n'
            '  xmlns:con="http://www.opengis.net/citygml/construction/3.0"\n'
            '  xmlns:tran="http://www.opengis.net/citygml/transportation/3.0"\n'
            '  xmlns:dem="http://www.opengis.net/citygml/relief/3.0"\n'
            '  xmlns:veg="http://www.opengis.net/citygml/vegetation/3.0"\n'
            '  xmlns:wtr="http://www.opengis.net/citygml/waterbody/3.0"\n'
            '  xmlns:frn="http://www.opengis.net/citygml/cityfurniture/3.0"\n'
            '  xmlns:gen="http://www.opengis.net/citygml/generics/3.0"\n'
            '  xmlns:gml="http://www.opengis.net/gml/3.2"\n'
            '  xmlns:xlink="http://www.w3.org/1999/xlink"\n'
            '  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
            '  xsi:schemaLocation="\n'
            '    http://www.opengis.net/citygml/3.0 https://schemas.opengis.net/citygml/3.0/core.xsd\n'
            '    http://www.opengis.net/citygml/building/3.0 https://schemas.opengis.net/citygml/building/3.0/building.xsd\n'
            '    http://www.opengis.net/citygml/construction/3.0 https://schemas.opengis.net/citygml/construction/3.0/construction.xsd\n'
            '    http://www.opengis.net/citygml/transportation/3.0 https://schemas.opengis.net/citygml/transportation/3.0/transportation.xsd\n'
            '    http://www.opengis.net/citygml/relief/3.0 https://schemas.opengis.net/citygml/relief/3.0/relief.xsd\n'
            '    http://www.opengis.net/citygml/vegetation/3.0 https://schemas.opengis.net/citygml/vegetation/3.0/vegetation.xsd\n'
            '    http://www.opengis.net/citygml/waterbody/3.0 https://schemas.opengis.net/citygml/waterbody/3.0/waterBody.xsd\n'
            '    http://www.opengis.net/citygml/cityfurniture/3.0 https://schemas.opengis.net/citygml/cityfurniture/3.0/cityFurniture.xsd\n'
            '    http://www.opengis.net/citygml/generics/3.0 https://schemas.opengis.net/citygml/generics/3.0/generics.xsd">\n'
        )
        f.write(
            "  <gml:description>Rozbudowany model 3D OGC CityGML 3.0 dzielnicy Mokotów (OT_ADMS_A, 35.39 km2): "
            "zabudowa BDOT10k, pasy ruchu granularity=lane i pojedyncze nitki torowe (BDOT10k+OSM), "
            "pełna warstwa Vegetation (OT_OIPR_P, OT_PTLZ_A, OT_PTTR_A, OT_PTUT_A) oraz wiaty przystankowe LoD2 CityFurniture.</gml:description>\n"
        )
        f.write("  <gml:name>Dzielnica Mokotów (OT_ADMS_A) — CityGML 3.0</gml:name>\n")
        f.write(f'  <gml:boundedBy><gml:Envelope srsName="{SRS_NAME}" srsDimension="3"><gml:lowerCorner>{e_min:.2f} {n_min:.2f} {z_min_terr:.2f}</gml:lowerCorner><gml:upperCorner>{e_max:.2f} {n_max:.2f} {z_max_all:.2f}</gml:upperCorner></gml:Envelope></gml:boundedBy>\n')
        f.write(f"  <core:creationDate>{CREATION_DATE}</core:creationDate>\n")

        # 1. dem:ReliefFeature
        f.write('  <core:cityObjectMember><dem:ReliefFeature gml:id="RELIEF_NMT_MOKOTOW_FULL">\n')
        f.write("    <gml:name>NMT Dzielnicy Mokotów (GUGiK PL-EVRF2007-NH)</gml:name>\n")
        f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
        f.write("    <dem:lod>1</dem:lod>\n")
        f.write('    <dem:reliefComponent><dem:TINRelief gml:id="TIN_MOKOTOW_FULL"><dem:lod>1</dem:lod><dem:tin>\n')
        f.write(f'      <gml:TriangulatedSurface gml:id="TIN_SURF_MOKOTOW" srsName="{SRS_NAME}" srsDimension="3"><gml:patches>\n')
        for tri in relief["tin_tris_gml"]:
            f.write(f"        <gml:Triangle><gml:exterior><gml:LinearRing><gml:posList>{_fmt3(tri)}</gml:posList></gml:LinearRing></gml:exterior></gml:Triangle>\n")
        f.write("      </gml:patches></gml:TriangulatedSurface></dem:tin></dem:TINRelief></dem:reliefComponent>\n")
        f.write("  </dem:ReliefFeature></core:cityObjectMember>\n")

        # 2. bldg:Building (ALL ~13,400 BDOT10k buildings)
        for b in buildings["records"]:
            bid, ext, z0, z1 = b["id"], b["ext"], b["zg"], b["zr"]
            g_ring = [(e, n, z0) for e, n in reversed(ext)]
            r_ring = [(e, n, z1) for e, n in ext]
            m = len(ext)
            f.write(f'  <core:cityObjectMember><bldg:Building gml:id="{bid}">\n')
            f.write(f"    <gml:name>{xml_esc(b['name'])}</gml:name>\n")
            f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            _write_gen(f, {
                "osiedle": b["osiedle"], "egib_id": b["egib"],
                "height_source": b["h_src"], "osm_ground_floor_pois": b.get("pois", ""),
            }, "    ")
            f.write(f'    <core:boundary><con:GroundSurface gml:id="{bid}_g"><core:lod2MultiSurface><gml:MultiSurface gml:id="{bid}_gms" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
            _write_poly(f, f"{bid}_gp", g_ring, None, "")
            f.write("    </gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface></con:GroundSurface></core:boundary>\n")
            f.write(f'    <core:boundary><con:WallSurface gml:id="{bid}_w"><core:lod2MultiSurface><gml:MultiSurface gml:id="{bid}_wms" srsName="{SRS_NAME}" srsDimension="3">\n')
            for wi in range(m):
                e0_, n0_ = ext[wi]
                e1_, n1_ = ext[(wi + 1) % m]
                f.write("      <gml:surfaceMember>")
                _write_poly(f, f"{bid}_w{wi}", [(e0_, n0_, z0), (e1_, n1_, z0), (e1_, n1_, z1), (e0_, n0_, z1)], None, "")
                f.write("      </gml:surfaceMember>\n")
            f.write("    </gml:MultiSurface></core:lod2MultiSurface></con:WallSurface></core:boundary>\n")
            f.write(f'    <core:boundary><con:RoofSurface gml:id="{bid}_r"><core:lod2MultiSurface><gml:MultiSurface gml:id="{bid}_rms" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
            _write_poly(f, f"{bid}_rp", r_ring, None, "")
            f.write("    </gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface></con:RoofSurface></core:boundary>\n")
            f.write(f'    <core:lod1Solid><gml:Solid gml:id="{bid}_s1" srsName="{SRS_NAME}" srsDimension="3"><gml:exterior><gml:Shell gml:id="{bid}_sh1"><gml:surfaceMember xlink:href="#{bid}_gp"/><gml:surfaceMember xlink:href="#{bid}_rp"/>')
            for wi in range(m):
                f.write(f'<gml:surfaceMember xlink:href="#{bid}_w{wi}"/>')
            f.write("</gml:Shell></gml:exterior></gml:Solid></core:lod1Solid>\n")
            f.write(f'    <con:height><con:Height><con:highReference>highestRoofEdge</con:highReference><con:lowReference>lowestGroundPoint</con:lowReference><con:status>{b["h_status"]}</con:status><con:value uom="m">{b["h"]:.1f}</con:value></con:Height></con:height>\n')
            f.write(f"    <bldg:class>{b['bldg_class']}</bldg:class>\n")
            f.write(f"    <bldg:function>{xml_esc(b['fn'])}</bldg:function>\n")
            for u_code in b.get("usages", []):
                f.write(f"    <bldg:usage>{xml_esc(u_code)}</bldg:usage>\n")
            f.write(f"    <bldg:storeysAboveGround>{b['st']}</bldg:storeysAboveGround>\n")
            f.write("  </bldg:Building></core:cityObjectMember>\n")

        # 3. tran:Road with granularity="lane" TrafficSpaces + tran:Intersection + AuxiliaryTrafficArea medians!
        for r_i, (st_name, secs) in enumerate(transport["road_gml_sections"].items(), start=1):
            rid = f"TRAN_ROAD_{r_i:04d}"
            f.write(f'  <core:cityObjectMember><tran:Road gml:id="{rid}">\n')
            f.write(f"    <gml:name>{xml_esc(st_name)}</gml:name>\n")
            f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            _write_gen(f, {
                "geometry_master": "BDOT10k OT_SKJZ_L",
                "z_offset_m": Z_OFF_SKJZ_ROAD,
                "lanes": secs[0]["lanes_meta"],
                "bus_lanes": secs[0]["bus_lanes"],
                "maxspeed": secs[0]["maxspeed"],
                "osm_timestamp": secs[0]["osm_timestamp"],
            }, "    ")
            # Attach roadside green medians / islands on Road #1 (valid per AbstractTransportationSpaceType before tran:class!)
            if r_i == 1:
                for med in transport["median_records"]:
                    mid = med["id"]
                    ext = orient_ccw_ring(med["poly"].exterior.coords)
                    if len(ext) < 3:
                        continue
                    r3 = [(e, n, round(dem.sample_nmt(e, n) + Z_OFF_MEDIAN, 1)) for e, n in ext]
                    f.write(f'    <tran:auxiliaryTrafficSpace><tran:AuxiliaryTrafficSpace gml:id="{mid}_ATS"><core:boundary><tran:AuxiliaryTrafficArea gml:id="{mid}_ATA"><core:lod2MultiSurface><gml:MultiSurface gml:id="{mid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
                    _write_poly(f, f"{mid}_P", r3, None, "")
                    f.write('</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><tran:function>greenMedian</tran:function><tran:surfaceMaterial>grass</tran:surfaceMaterial></tran:AuxiliaryTrafficArea></core:boundary><tran:function>greenMedian</tran:function><tran:granularity>way</tran:granularity></tran:AuxiliaryTrafficSpace></tran:auxiliaryTrafficSpace>\n')

            f.write(f"    <tran:class>{xml_esc(secs[0]['klasa'])}</tran:class>\n")
            f.write("    <tran:function>road</tran:function>\n")
            for s_i, sec in enumerate(secs, start=1):
                sid = f"{rid}_S{s_i}"
                f.write(f'    <tran:section><tran:Section gml:id="{sid}">\n')
                _write_gen(f, {
                    "overture_id": sec.get("overture_id", ""),
                    "overture_lrs_between": sec.get("ov_lrs", ""),
                    "overture_speed_limit": sec.get("ov_spd", ""),
                    "overture_surface": sec.get("ov_surf", ""),
                    "overture_access": sec.get("ov_acc", ""),
                    "overture_class": sec.get("ov_cls", ""),
                    "lanes_count": sec.get("lanes_meta", ""),
                }, "      ")
                for ln in sec["lanes"]:
                    lid = f"{sid}_L{ln['index']}"
                    z_ln = ln.get("z_off", Z_OFF_SKJZ_ROAD)
                    if "ring3" in ln:
                        ring3 = ln["ring3"]
                        if len(ring3) < 3:
                            continue
                        holes3 = ln.get("holes3") or None
                    elif "poly" in ln:
                        ext = orient_ccw_ring(ln["poly"].exterior.coords)
                        if len(ext) < 3:
                            continue
                        ring3 = [(e, n, round(dem.sample_nmt(e, n) + z_ln, 2)) for e, n in ext]
                        holes3 = [
                            [(e, n, round(dem.sample_nmt(e, n) + z_ln, 2)) for e, n in reversed(orient_ccw_ring(h.coords))]
                            for h in ln["poly"].interiors if len(orient_ccw_ring(h.coords)) >= 3
                        ]
                    else:
                        ring2 = ln["L"] + list(reversed(ln["R"]))
                        ring3 = [(e, n, round(dem.sample_nmt(e, n) + z_ln, 2)) for e, n in ring2]
                        holes3 = None
                    usage_val = xml_esc(ln.get("usage") or sec.get("ov_usage") or "car")
                    f.write(f'      <tran:trafficSpace><tran:TrafficSpace gml:id="{lid}_TS">')
                    if sec.get("maxspeed"):
                        f.write(f'<core:genericAttribute><gen:StringAttribute><gen:name>speed_limit</gen:name><gen:value>{xml_esc(str(sec["maxspeed"]))}</gen:value></gen:StringAttribute></core:genericAttribute>')
                    f.write(f'<core:boundary><tran:TrafficArea gml:id="{lid}_TA"><core:lod2MultiSurface><gml:MultiSurface gml:id="{lid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
                    _write_poly(f, f"{lid}_P", ring3, holes3, "")
                    f.write(f'</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><tran:function>{ln["func"]}</tran:function><tran:usage>{usage_val}</tran:usage><tran:surfaceMaterial>{xml_esc(sec["material"])}</tran:surfaceMaterial></tran:TrafficArea></core:boundary><tran:function>{ln["func"]}</tran:function><tran:usage>{usage_val}</tran:usage><tran:granularity>lane</tran:granularity><tran:trafficDirection>{ln["direction"]}</tran:trafficDirection></tran:TrafficSpace></tran:trafficSpace>\n')
                f.write("    </tran:Section></tran:section>\n")

            if r_i == 1:
                for isec in transport["intersections_gml"]:
                    iid = isec["gml_id"]
                    polys = isec.get("polys", [isec["poly"]] if "poly" in isec else [])
                    valid_polys = []
                    z_fn_i = isec.get("z_fn")
                    for ip in polys:
                        ext = orient_ccw_ring(ip.exterior.coords)
                        if len(ext) >= 3:
                            r3 = [(e, n, round((z_fn_i(e, n) if z_fn_i else dem.sample_nmt(e, n)) + Z_OFF_INTERSECTION, 2)) for e, n in ext]
                            h3 = [
                                [(e, n, round((z_fn_i(e, n) if z_fn_i else dem.sample_nmt(e, n)) + Z_OFF_INTERSECTION, 2)) for e, n in reversed(orient_ccw_ring(h.coords))]
                                for h in ip.interiors if len(orient_ccw_ring(h.coords)) >= 3
                            ]
                            valid_polys.append((r3, h3))
                    if not valid_polys:
                        continue
                    f.write(f'    <tran:intersection><tran:Intersection gml:id="{iid}"><gml:name>{xml_esc(isec["name"])}</gml:name>')
                    ov_c = isec.get("ov_conn")
                    if ov_c:
                        _write_gen(f, {
                            "overture_id": ov_c["overture_id"],
                            "overture_connector_dist_m": ov_c["dist_m"],
                            "overture_incident_roads": ov_c["incident_count"],
                            "overture_prohibited_turns": ov_c["prohibited_count"],
                            "permitted_relations": ov_c["permitted_relations"],
                        }, "")
                    f.write(f'<tran:trafficSpace><tran:TrafficSpace gml:id="{iid}_TS"><core:boundary><tran:TrafficArea gml:id="{iid}_TA"><core:lod2MultiSurface><gml:MultiSurface gml:id="{iid}_MS" srsName="{SRS_NAME}" srsDimension="3">')
                    for pi, (r3, h3) in enumerate(valid_polys):
                        f.write("<gml:surfaceMember>")
                        _write_poly(f, f"{iid}_P{pi}", r3, h3, "")
                        f.write("</gml:surfaceMember>")
                    f.write('</gml:MultiSurface></core:lod2MultiSurface><tran:function>roadIntersection</tran:function></tran:TrafficArea></core:boundary><tran:function>roadIntersection</tran:function><tran:granularity>way</tran:granularity></tran:TrafficSpace></tran:trafficSpace><tran:class>intersection</tran:class></tran:Intersection></tran:intersection>\n')
            f.write("  </tran:Road></core:cityObjectMember>\n")

        # 4. tran:Railway — independent active OSM tracks in OT_ADMS_A (densified <= 2.0 m)
        if transport["track_records"]:
            f.write('  <core:cityObjectMember><tran:Railway gml:id="TRAN_RAILWAY_MOKOTOW_TRACKS">\n')
            f.write("    <gml:name>Czynne pojedyncze tory tramwajowe i kolejowe Mokotowa (OSM w OT_ADMS_A)</gml:name>\n")
            f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            _write_gen(f, {
                "z_offset_m": Z_OFF_SKTR_TRACK, "rails_z_offset_m": 0.12,
                "densify_max_m": 2.0, "track_count": len(transport["track_records"]),
            }, "    ")
            for tr in transport["track_records"]:
                tid = tr["id"]
                if "ring3" in tr:
                    ring3 = tr["ring3"]
                else:
                    ring2 = tr["L"] + list(reversed(tr["R"]))
                    ring3 = [(e, n, round(dem.sample_nmt(e, n) + Z_OFF_SKTR_TRACK, 2)) for e, n in ring2]
                f.write(f'    <tran:trafficSpace><tran:TrafficSpace gml:id="{tid}_TS"><core:boundary><tran:TrafficArea gml:id="{tid}_TA"><core:lod2MultiSurface><gml:MultiSurface gml:id="{tid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
                _write_poly(f, f"{tid}_P", ring3, None, "")
                f.write(f'</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><tran:function>{tr["rw_type"]}Track</tran:function><tran:surfaceMaterial>ballastAndRails</tran:surfaceMaterial></tran:TrafficArea></core:boundary><tran:function>{tr["rw_type"]}Track</tran:function><tran:granularity>lane</tran:granularity><tran:trafficDirection>forwards</tran:trafficDirection></tran:TrafficSpace></tran:trafficSpace>\n')
            f.write("    <tran:class>tramAndRail</tran:class>\n")
            f.write("  </tran:Railway></core:cityObjectMember>\n")

        # 5. tran:Square (OT_PTKM_A with interior holes + OT_PTPL_A)
        for sq in transport["ptkm_records"]:
            sid = sq["id"]
            ext = orient_ccw_ring(sq["poly"].exterior.coords)
            if len(ext) < 3:
                continue
            ext3 = [(e, n, round(dem.sample_nmt(e, n) + Z_OFF_PTKM, 1)) for e, n in ext]
            holes3 = [
                [(e, n, round(dem.sample_nmt(e, n) + Z_OFF_PTKM, 1)) for e, n in reversed(orient_ccw_ring(h.coords))]
                for h in sq["poly"].interiors if len(orient_ccw_ring(h.coords)) >= 3
            ]
            f.write(f'  <core:cityObjectMember><tran:Square gml:id="{sid}"><gml:name>{xml_esc(sq["name"])}</gml:name><core:creationDate>{CREATION_DATE}</core:creationDate><tran:auxiliaryTrafficSpace><tran:AuxiliaryTrafficSpace gml:id="{sid}_ATS"><core:boundary><tran:AuxiliaryTrafficArea gml:id="{sid}_ATA"><core:lod2MultiSurface><gml:MultiSurface gml:id="{sid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
            _write_poly(f, f"{sid}_P", ext3, holes3, "")
            f.write(f'</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><tran:function>{sq["kind"]}</tran:function></tran:AuxiliaryTrafficArea></core:boundary><tran:function>{sq["kind"]}</tran:function></tran:AuxiliaryTrafficSpace></tran:auxiliaryTrafficSpace><tran:class>{sq["kind"]}</tran:class></tran:Square></core:cityObjectMember>\n')

        # 6. veg:PlantCover (BDOT10k OT_PTLZ_A, OT_PTUT_A, OT_KUSK_A, OT_PTTR_A at Z + 0.015 m)
        for pc in vegetation["pc_records"]:
            pid = pc["id"]
            ext = orient_ccw_ring(pc["poly"].exterior.coords)
            if len(ext) < 3:
                continue
            ext3 = [(e, n, round(dem.sample_nmt(e, n) + Z_OFF_PLANTCOVER, 1)) for e, n in ext]
            f.write(f'  <core:cityObjectMember><veg:PlantCover gml:id="{pid}"><gml:name>{xml_esc(pc["name"])}</gml:name><core:creationDate>{CREATION_DATE}</core:creationDate><core:lod2MultiSurface><gml:MultiSurface gml:id="{pid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
            _write_poly(f, f"{pid}_P", ext3, None, "")
            f.write(f'</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><veg:class>{xml_esc(pc["kind"])}</veg:class><veg:averageHeight uom="m">{pc["avg_h"]:.1f}</veg:averageHeight></veg:PlantCover></core:cityObjectMember>\n')

        # 7. veg:SolitaryVegetationObject (BDOT10k OT_OIPR_P trees & natural monuments)
        for tr in vegetation["tree_records"]:
            tid = tr["id"]
            f.write(f'  <core:cityObjectMember><veg:SolitaryVegetationObject gml:id="{tid}">\n')
            f.write(f"    <gml:name>{xml_esc(tr['name'])}</gml:name>\n")
            f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            _write_gen(f, {"bdot10k_id": tr["bdot_id"], "pomnik_przyrody": tr["monument"], "height_source": tr["h_src"]}, "    ")
            f.write(f'    <core:lod0Point><gml:Point gml:id="{tid}_PT" srsName="{SRS_NAME}" srsDimension="3"><gml:pos>{tr["e"]:.1f} {tr["n"]:.1f} {tr["z"]:.1f}</gml:pos></gml:Point></core:lod0Point>\n')
            f.write(f"    <veg:class>{'naturalMonumentTree' if tr['monument'] else 'tree'}</veg:class>\n")
            f.write(f"    <veg:species>{tr['species']}</veg:species>\n")
            f.write(f'    <veg:height uom="m">{tr["h"]:.1f}</veg:height>\n')
            f.write(f'    <veg:trunkDiameter uom="m">{tr["trunk"]:.2f}</veg:trunkDiameter>\n')
            f.write(f'    <veg:crownDiameter uom="m">{tr["crown"]:.1f}</veg:crownDiameter>\n')
            f.write("  </veg:SolitaryVegetationObject></core:cityObjectMember>\n")

        # 8. wtr:WaterBody
        for wb in water["records"]:
            wid = wb["id"]
            ext = orient_ccw_ring(wb["poly"].exterior.coords)
            if len(ext) < 3:
                continue
            ext3 = [(e, n, wb["zw"]) for e, n in ext]
            f.write(f'  <core:cityObjectMember><wtr:WaterBody gml:id="{wid}"><gml:name>{xml_esc(wb["name"])}</gml:name><core:creationDate>{CREATION_DATE}</core:creationDate><core:lod2MultiSurface><gml:MultiSurface gml:id="{wid}_MS" srsName="{SRS_NAME}" srsDimension="3"><gml:surfaceMember>')
            _write_poly(f, f"{wid}_P", ext3, None, "")
            f.write(f'</gml:surfaceMember></gml:MultiSurface></core:lod2MultiSurface><wtr:class>{xml_esc(wb["kind"])}</wtr:class></wtr:WaterBody></core:cityObjectMember>\n')

        # 9. frn:CityFurniture (Extruded 0.30m OSM Platforms + Seated LoD2 Shelters + 5 active Metro M1)
        for pl in furniture.get("platforms", []):
            pid = pl["id"]
            ext, ez0, ez1 = pl["ext"], pl["ext_z0"], pl["ext_z1"]
            m_p = len(ext)
            if m_p < 3:
                continue
            f.write(f'  <core:cityObjectMember><frn:CityFurniture gml:id="{pid}">\n')
            f.write(f"    <gml:name>{xml_esc(pl['name'])}</gml:name>\n")
            f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            _write_gen(f, {
                "osm_id": pl["osm_id"], "platform_mode": pl["mode"], "ref": pl["ref"],
                "surface": pl["surface"], "tactile_paving": pl["tactile_paving"],
                "lit": pl["lit"], "height_m": 0.30, "area_m2": pl["area"],
            }, "    ")
            top_ring = [(ext[i][0], ext[i][1], ez1[i]) for i in range(m_p)]
            f.write(f'    <core:lod2MultiSurface><gml:MultiSurface gml:id="{pid}_MS" srsName="{SRS_NAME}" srsDimension="3">\n')
            f.write("      <gml:surfaceMember>")
            _write_poly(f, f"{pid}_TOP", top_ring, None, "")
            f.write("</gml:surfaceMember>\n")
            for wi in range(m_p):
                ni = (wi + 1) % m_p
                e0_, n0_ = ext[wi]
                e1_, n1_ = ext[ni]
                f.write("      <gml:surfaceMember>")
                _write_poly(f, f"{pid}_W{wi}", [(e0_, n0_, ez0[wi]), (e1_, n1_, ez0[ni]), (e1_, n1_, ez1[ni]), (e0_, n0_, ez1[wi])], None, "")
                f.write("</gml:surfaceMember>\n")
            f.write("    </gml:MultiSurface></core:lod2MultiSurface>\n")
            f.write("    <frn:class>transitPlatform</frn:class>\n")
            f.write(f"    <frn:function>{xml_esc(pl['mode'])}Platform</frn:function>\n")
            f.write("  </frn:CityFurniture></core:cityObjectMember>\n")

        for st in furniture["stops"]:
            sid = st["id"]
            f.write(f'  <core:cityObjectMember><frn:CityFurniture gml:id="{sid}">\n')
            f.write(f"    <gml:name>{xml_esc(st['name'])}</gml:name>\n")
            f.write(f"    <core:creationDate>{CREATION_DATE}</core:creationDate>\n")
            _write_gen(f, {
                "ref": st["ref"], "network": st["network"],
                "public_transport": st["public_transport"], "stop_mode": st.get("stop_mode", "bus"),
                "shelter": st["shelter"], "bench": st.get("bench", ""),
                "bin": st.get("bin", ""), "tactile_paving": st.get("tactile_paving", ""),
                "lit": st.get("lit", ""), "azimuth_deg": st["az_deg"],
                "aligned_to": st["corridor"], "platform_id": st.get("platform_id", ""),
                "osm_master": True,
            }, "    ")
            f.write(f'    <core:lod0Point><gml:Point gml:id="{sid}_PT" srsName="{SRS_NAME}" srsDimension="3"><gml:pos>{st["e"]:.1f} {st["n"]:.1f} {st["z"]:.2f}</gml:pos></gml:Point></core:lod0Point>\n')
            # LoD2 MultiSurface: synthetic pad only when NOT seated on an extruded OSM platform polygon
            has_pad = st.get("has_synthetic_pad", 1) == 1
            if has_pad or st["has_shelter"]:
                f.write(f'    <core:lod2MultiSurface><gml:MultiSurface gml:id="{sid}_MS" srsName="{SRS_NAME}" srsDimension="3">')
                if has_pad:
                    plat_rect = _oriented_rect_3d(st["e"], st["n"], st["z"] + Z_OFF_PLATFORM, 3.25, 1.1, st["rot_y"])
                    f.write("<gml:surfaceMember>")
                    _write_poly(f, f"{sid}_PLAT", plat_rect, None, "")
                    f.write("</gml:surfaceMember>")
                if st["has_shelter"]:
                    roof_rect = _oriented_rect_3d(st["e"], st["n"], st["z"] + (2.55 if has_pad else 2.40), 1.9, 0.78, st["rot_y"])
                    f.write("<gml:surfaceMember>")
                    _write_poly(f, f"{sid}_ROOF", roof_rect, None, "")
                    f.write("</gml:surfaceMember>")
                f.write("</gml:MultiSurface></core:lod2MultiSurface>\n")
            f.write(f"    <frn:class>{'busShelter' if st['has_shelter'] else 'transitStopPole'}</frn:class>\n")
            f.write(f"    <frn:function>{xml_esc(st['kind'])}</frn:function>\n")
            f.write("  </frn:CityFurniture></core:cityObjectMember>\n")

        for mt in furniture["metro"]:
            mid = mt["id"]
            f.write(f'  <core:cityObjectMember><frn:CityFurniture gml:id="{mid}"><gml:name>{xml_esc(mt["name"])}</gml:name><core:creationDate>{CREATION_DATE}</core:creationDate>')
            _write_gen(f, {"ref": mt["ref"], "network": mt["network"], "public_transport": mt["public_transport"]}, "")
            f.write(f'<core:lod0Point><gml:Point gml:id="{mid}_PT" srsName="{SRS_NAME}" srsDimension="3"><gml:pos>{mt["e"]:.1f} {mt["n"]:.1f} {mt["z"]:.1f}</gml:pos></gml:Point></core:lod0Point><frn:class>metro_station</frn:class><frn:function>stacja metra M1</frn:function></frn:CityFurniture></core:cityObjectMember>\n')

        f.write("</core:CityModel>\n")

    # Compress to .gml.gz for GitHub Pages
    with open(GML_OUTPUT_PATH, "rb") as fin, gzip.open(GML_GZ_OUTPUT_PATH, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)

    return (
        round(os.path.getsize(GML_OUTPUT_PATH) / (1024 * 1024), 2),
        round(os.path.getsize(GML_GZ_OUTPUT_PATH) / (1024 * 1024), 2),
    )
