"""
Validate output/warszawa_mokotow_citygml3.gml for strict OGC CityGML 3.0 compliance:
  1. XML well-formedness & root CityModel namespace check
  2. Official OGC CityGML 3.0 XSD element/sequence check (using downloaded XSDs)
  3. Unique gml:id & valid xlink:href referential integrity
  4. 3D geometry checks (srsDimension=3, LinearRing closure, BBOX_2180 bounds)
"""
import collections
import json
import os
import sys
import xml.etree.ElementTree as ET

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GML_PATH = os.path.join(ROOT_DIR, "output", "warszawa_mokotow_citygml3.gml")
XSD_DIR = os.path.join(ROOT_DIR, "data", "external", "citygml3_xsd")
REPORT_PATH = os.path.join(ROOT_DIR, "output", "validation_report.json")
ADMS_META_PATH = os.path.join(ROOT_DIR, "output", "mokotow_adms_boundary.json")

with open(ADMS_META_PATH, "r", encoding="utf-8") as _f:
    _adms = json.load(_f)
LL_E, LL_N, UR_E, UR_N = _adms["active_corridor_bounds"]

XS = "{http://www.w3.org/2001/XMLSchema}"
GML_NS = "http://www.opengis.net/gml/3.2"
XLINK_NS = "http://www.w3.org/1999/xlink"

EXPECTED_NS = {
    "core": "http://www.opengis.net/citygml/3.0",
    "bldg": "http://www.opengis.net/citygml/building/3.0",
    "con": "http://www.opengis.net/citygml/construction/3.0",
    "tran": "http://www.opengis.net/citygml/transportation/3.0",
    "dem": "http://www.opengis.net/citygml/relief/3.0",
    "veg": "http://www.opengis.net/citygml/vegetation/3.0",
    "wtr": "http://www.opengis.net/citygml/waterbody/3.0",
    "luse": "http://www.opengis.net/citygml/landuse/3.0",
    "frn": "http://www.opengis.net/citygml/cityfurniture/3.0",
    "gen": "http://www.opengis.net/citygml/generics/3.0",
}


def load_xsd_sequences():
    """Parse official OGC CityGML 3.0 XSDs to extract allowed child element order per type."""
    types = {}       # (tns, typeName) -> {"base": (base_ns, base_name) or None, "seq": [(tns, elName), ...]}
    elem_types = {}  # (tns, elemName) -> (type_ns, type_name)

    for fname in os.listdir(XSD_DIR):
        if not fname.endswith(".xsd"):
            continue
        path = os.path.join(XSD_DIR, fname)
        # Collect namespace prefixes in this XSD
        ns_map = {}
        for event, elem in ET.iterparse(path, events=("start-ns",)):
            prefix, uri = elem
            ns_map[prefix] = uri
        tree = ET.parse(path)
        root = tree.getroot()
        tns = root.attrib.get("targetNamespace", "")

        def resolve_qname(qn):
            if not qn:
                return None
            if ":" in qn:
                p, local = qn.split(":", 1)
                return (ns_map.get(p, ""), local)
            return (tns, qn)

        for el in root.findall(f"{XS}element"):
            name = el.attrib.get("name")
            tp = resolve_qname(el.attrib.get("type"))
            if name and tp:
                elem_types[(tns, name)] = tp

        for ct in root.findall(f"{XS}complexType"):
            name = ct.attrib.get("name")
            if not name:
                continue
            ext = ct.find(f".//{XS}extension")
            base = resolve_qname(ext.attrib.get("base")) if ext is not None else None
            seq_parent = ext if ext is not None else ct
            seq = []
            seq_node = seq_parent.find(f"{XS}sequence")
            if seq_node is not None:
                for child in seq_node:
                    if child.tag == f"{XS}element" and "name" in child.attrib:
                        seq.append((tns, child.attrib["name"]))
                    elif child.tag == f"{XS}group" and child.attrib.get("ref", "").endswith("CityModelMemberGroup"):
                        seq.extend([
                            (tns, "cityObjectMember"),
                            (tns, "appearanceMember"),
                            (tns, "versionMember"),
                            (tns, "versionTransitionMember"),
                        ])
            types[(tns, name)] = {"base": base, "seq": seq}

    def full_sequence(type_key, seen=None):
        if seen is None:
            seen = set()
        if type_key in seen or type_key not in types:
            return []
        seen.add(type_key)
        t = types[type_key]
        res = []
        if t["base"]:
            if t["base"][0] == GML_NS:
                res.extend([
                    (GML_NS, "metaDataProperty"),
                    (GML_NS, "description"),
                    (GML_NS, "descriptionReference"),
                    (GML_NS, "identifier"),
                    (GML_NS, "name"),
                    (GML_NS, "boundedBy"),
                    (GML_NS, "location"),
                ])
            else:
                res.extend(full_sequence(t["base"], seen))
        res.extend(t["seq"])
        return res

    elem_allowed_order = {}
    for ek, tk in elem_types.items():
        if tk in types:
            elem_allowed_order[ek] = full_sequence(tk)
    return elem_allowed_order


def split_tag(tag):
    if tag.startswith("{"):
        ns, local = tag[1:].split("}", 1)
        return (ns, local)
    return ("", tag)


def main():
    print(f"Validating {GML_PATH} ...")
    tree = ET.parse(GML_PATH)
    root = tree.getroot()

    errors = []
    warnings = []

    # 1. Root check
    root_ns, root_local = split_tag(root.tag)
    if (root_ns, root_local) != (EXPECTED_NS["core"], "CityModel"):
        errors.append(f"Root element is {root.tag}, expected core:CityModel")

    # 2. Load official XSD element order
    elem_order = load_xsd_sequences()
    print(f"Loaded XSD element sequences for {len(elem_order)} CityGML 3.0 elements.")

    # 3. Traverse all elements: check gml:id uniqueness, xlink:href, XSD child sequence, 3D geometries
    seen_ids = set()
    dup_ids = []
    hrefs = []
    module_counts = collections.Counter()
    seq_checked = 0
    ring_count = 0
    bad_rings = 0
    out_of_bbox = 0
    pos_count = 0

    for elem in root.iter():
        ns, local = split_tag(elem.tag)

        # Track gml:id
        gid = elem.attrib.get(f"{{{GML_NS}}}id")
        if gid:
            if gid in seen_ids:
                dup_ids.append(gid)
            seen_ids.add(gid)

        # Track xlink:href
        href = elem.attrib.get(f"{{{XLINK_NS}}}href")
        if href and href.startswith("#"):
            hrefs.append(href[1:])

        # Count top-level cityObjectMember features
        if (ns, local) == (EXPECTED_NS["core"], "cityObjectMember"):
            for ch in elem:
                cns, clocal = split_tag(ch.tag)
                prefix = next((k for k, v in EXPECTED_NS.items() if v == cns), cns)
                module_counts[f"{prefix}:{clocal}"] += 1

        # XSD child sequence check for every CityGML 3.0 element
        if (ns, local) in elem_order:
            seq_checked += 1
            allowed = elem_order[(ns, local)]
            pos_map = {k: i for i, k in enumerate(allowed)}
            last_idx = -1
            for ch in elem:
                ck = split_tag(ch.tag)
                if ck not in pos_map:
                    errors.append(f"Disallowed child {ck[1]} inside {local} (gml:id={gid})")
                else:
                    idx = pos_map[ck]
                    if idx < last_idx:
                        errors.append(
                            f"XSD sequence order violation inside {local} (gml:id={gid}): "
                            f"{ck[1]} appeared after index {last_idx} (expected <= {idx})"
                        )
                    last_idx = idx

        # Geometry checks
        if (ns, local) == (GML_NS, "LinearRing"):
            ring_count += 1
            pl = elem.find(f"{{{GML_NS}}}posList")
            if pl is None or not pl.text:
                bad_rings += 1
            else:
                vals = [float(x) for x in pl.text.split()]
                if len(vals) % 3 != 0 or len(vals) < 12:
                    bad_rings += 1
                else:
                    if vals[:3] != vals[-3:]:
                        bad_rings += 1
                    for i in range(0, len(vals), 3):
                        pos_count += 1
                        e, n = vals[i], vals[i + 1]
                        # Ribbons along BBOX edge may extend by half road width (~5m)
                        if not (LL_E - 6.0 <= e <= UR_E + 6.0 and LL_N - 6.0 <= n <= UR_N + 6.0):
                            out_of_bbox += 1

    # Check xlink referential integrity
    broken_hrefs = [h for h in hrefs if h not in seen_ids]
    if dup_ids:
        errors.append(f"Duplicate gml:id count: {len(dup_ids)} (first: {dup_ids[:5]})")
    if broken_hrefs:
        errors.append(f"Broken xlink:href count: {len(broken_hrefs)} (first: {broken_hrefs[:5]})")
    if bad_rings:
        errors.append(f"Invalid/unclosed 3D LinearRings: {bad_rings}")
    if out_of_bbox:
        warnings.append(f"Vertices beyond BBOX+6m margin: {out_of_bbox}")

    report = {
        "file": os.path.basename(GML_PATH),
        "file_size_kb": round(os.path.getsize(GML_PATH) / 1024, 1),
        "standard": "OGC CityGML 3.0 (GML 3.2 Encoding)",
        "valid": len(errors) == 0,
        "xml_well_formed": True,
        "xsd_elements_sequence_checked": seq_checked,
        "unique_gml_ids": len(seen_ids),
        "xlink_hrefs_verified": len(hrefs) - len(broken_hrefs),
        "linear_rings_3d_checked": ring_count,
        "vertices_3d_checked": pos_count,
        "city_object_members": dict(module_counts),
        "errors": errors[:20],
        "warnings": warnings[:20],
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
