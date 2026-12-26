"""Geospatial coordinate conversions, Shapely geometry helpers, triangulation, and binary packing."""
import datetime
import math
import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon


def log(msg):
    print(msg, flush=True)


def parse_iso_dt(s):
    if not s:
        return None
    s = s.strip()
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt
    except Exception:
        return None


def wgs84_to_2180(lat, lon):
    a = 6378137.0
    f = 1.0 / 298.257222101
    e2 = 2 * f - f * f
    ep2 = e2 / (1 - e2)
    k0 = 0.9993
    phi = math.radians(lat)
    lam = math.radians(lon)
    lam0 = math.radians(19.0)
    N = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    T = math.tan(phi) ** 2
    C = ep2 * math.cos(phi) ** 2
    A = math.cos(phi) * (lam - lam0)
    M = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * math.sin(2 * phi)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * math.sin(4 * phi)
        - (35 * e2**3 / 3072) * math.sin(6 * phi)
    )
    E = 500000.0 + k0 * N * (
        A
        + (1 - T + C) * A**3 / 6.0
        + (5 - 18 * T + T**2 + 72 * C - 58 * ep2) * A**5 / 120.0
    )
    No = -5300000.0 + k0 * (
        M
        + N * math.tan(phi) * (
            A**2 / 2.0
            + (5 - T + 9 * C + 4 * C**2) * A**4 / 24.0
            + (61 - 58 * T + T**2 + 600 * C - 330 * ep2) * A**6 / 720.0
        )
    )
    return E, No


def epsg2180_to_wgs84(E, No):
    """Exact inverse Transverse Mercator projection from EPSG:2180 (PUWG 1992) to WGS84 (lat, lon)."""
    a = 6378137.0
    f = 1.0 / 298.257222101
    e2 = 2 * f - f * f
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9993
    x = E - 500000.0
    y = No + 5300000.0
    M = y / k0
    mu = M / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))
    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * math.sin(8.0 * mu)
    )
    sin_p = math.sin(phi1)
    cos_p = math.cos(phi1)
    tan_p = math.tan(phi1)
    C1 = ep2 * cos_p * cos_p
    T1 = tan_p * tan_p
    N1 = a / math.sqrt(1.0 - e2 * sin_p * sin_p)
    R1 = a * (1.0 - e2) / ((1.0 - e2 * sin_p * sin_p) ** 1.5)
    D = x / (N1 * k0)
    lat = phi1 - (N1 * tan_p / R1) * (
        D**2 / 2.0
        - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1**2 - 9.0 * ep2) * D**4 / 24.0
        + (61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1**2 - 252.0 * ep2 - 3.0 * C1**2) * D**6 / 720.0
    )
    lon = math.radians(19.0) + (
        D
        - (1.0 + 2.0 * T1 + C1) * D**3 / 6.0
        + (5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1**2 + 8.0 * ep2 + 24.0 * T1**2) * D**5 / 120.0
    ) / cos_p
    return math.degrees(lat), math.degrees(lon)


def parse_poslist(text):
    nums = [float(x) for x in text.split()]
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]


def iter_polygons(geom, min_area=1.0):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        if geom.area >= min_area:
            yield geom
    elif isinstance(geom, MultiPolygon):
        for g in geom.geoms:
            if g.area >= min_area:
                yield g
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from iter_polygons(g, min_area)


def iter_lines(geom, min_len=0.5):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        if geom.length >= min_len:
            yield geom
    elif isinstance(geom, MultiLineString):
        for g in geom.geoms:
            if g.length >= min_len:
                yield g
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from iter_lines(g, min_len)


def orient_ccw_ring(coords):
    pts = list(coords)
    if len(pts) > 1 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-5:
        pts = pts[:-1]
    cleaned = []
    for p in pts:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 0.05:
            cleaned.append((float(p[0]), float(p[1])))
    if len(cleaned) > 1 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) < 0.05:
        cleaned.pop()
    if len(cleaned) < 3:
        return []
    a = sum(
        cleaned[i][0] * cleaned[(i + 1) % len(cleaned)][1]
        - cleaned[(i + 1) % len(cleaned)][0] * cleaned[i][1]
        for i in range(len(cleaned))
    )
    if a < 0:
        cleaned.reverse()
    return cleaned


def fast_ear_clip(poly):
    n = len(poly)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]
    if n == 4:
        def cr(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if cr(poly[0], poly[1], poly[2]) > 0 and cr(poly[1], poly[2], poly[3]) > 0 and cr(poly[2], poly[3], poly[0]) > 0 and cr(poly[3], poly[0], poly[1]) > 0:
            return [(0, 1, 2), (0, 2, 3)]

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def in_tri(p, a, b, c):
        return cross(a, b, p) >= -1e-7 and cross(b, c, p) >= -1e-7 and cross(c, a, p) >= -1e-7

    idx = list(range(n))
    tris = []
    guard = 0
    max_g = n * n + 10
    while len(idx) > 3 and guard < max_g:
        guard += 1
        found = False
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if cross(a, b, c) <= 1e-6:
                continue
            ok = True
            for j in idx:
                if j != i0 and j != i1 and j != i2 and in_tri(poly[j], a, b, c):
                    ok = False
                    break
            if ok:
                tris.append((i0, i1, i2))
                idx.pop(k)
                found = True
                break
        if not found:
            tris.append((idx[0], idx[1], idx[2]))
            idx.pop(1)
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def triangulate_polygon_to_tris_2d(poly, densify_step=None):
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return []
    out = []
    for sub in iter_polygons(poly, 0.25):
        if len(sub.interiors) == 0 and densify_step is None and len(sub.exterior.coords) <= 32:
            ring = orient_ccw_ring(sub.exterior.coords)
            if len(ring) >= 3:
                for i0, i1, i2 in fast_ear_clip(ring):
                    out.append((ring[i0], ring[i1], ring[i2]))
                continue
        p_use = shapely.segmentize(sub, max_segment_length=densify_step) if densify_step else sub
        try:
            cdt = shapely.constrained_delaunay_triangles(p_use)
        except Exception:
            cdt = shapely.constrained_delaunay_triangles(p_use.buffer(0))
        for tri in cdt.geoms:
            coords = list(tri.exterior.coords)[:3]
            if len(coords) < 3:
                continue
            area2 = (coords[1][0] - coords[0][0]) * (coords[2][1] - coords[0][1]) - (coords[1][1] - coords[0][1]) * (coords[2][0] - coords[0][0])
            if abs(area2) < 1e-5:
                continue
            if area2 < 0:
                coords = [coords[0], coords[2], coords[1]]
            out.append((coords[0], coords[1], coords[2]))
    return out


def compute_polyline_normals(line, densify_step=20.0):
    """Return deduplicated polyline points and left-hand unit normals at each point."""
    line_d = shapely.segmentize(line, max_segment_length=densify_step) if line.length > densify_step else line
    pts = list(line_d.coords)
    clean = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 0.2:
            clean.append(p)
    if len(clean) < 2:
        return [], []
    normals = []
    n = len(clean)
    for i in range(n):
        if i == 0:
            dx, dy = clean[1][0] - clean[0][0], clean[1][1] - clean[0][1]
        elif i == n - 1:
            dx, dy = clean[-1][0] - clean[-2][0], clean[-1][1] - clean[-2][1]
        else:
            dx1, dy1 = clean[i][0] - clean[i - 1][0], clean[i][1] - clean[i - 1][1]
            l1 = math.hypot(dx1, dy1) or 1.0
            dx2, dy2 = clean[i + 1][0] - clean[i][0], clean[i + 1][1] - clean[i][1]
            l2 = math.hypot(dx2, dy2) or 1.0
            dx, dy = dx1 / l1 + dx2 / l2, dy1 / l1 + dy2 / l2
        ln = math.hypot(dx, dy)
        normals.append((0.0, 1.0) if ln < 1e-9 else (-dy / ln, dx / ln))
    return clean, normals


def offset_strip(pts, normals, offset_left, offset_right):
    """Build left & right coordinate strips at signed lateral offsets along normals."""
    left_pts = [(p[0] + n[0] * offset_left, p[1] + n[1] * offset_left) for p, n in zip(pts, normals)]
    right_pts = [(p[0] + n[0] * offset_right, p[1] + n[1] * offset_right) for p, n in zip(pts, normals)]
    return left_pts, right_pts


def polyline_to_ribbon_strips(line, half_width, densify_step=20.0):
    pts, normals = compute_polyline_normals(line, densify_step)
    if len(pts) < 2:
        return [], [], []
    l_pts, r_pts = offset_strip(pts, normals, half_width, -half_width)
    return l_pts, r_pts, pts


def line_dir_unit(line):
    c0, c1 = line.coords[0], line.coords[-1]
    dx, dy = c1[0] - c0[0], c1[1] - c0[1]
    ln = math.hypot(dx, dy)
    return (dx / ln, dy / ln) if ln > 1e-6 else (1.0, 0.0)


def smooth_profile_gaussian_1d(pts, raw_z, sigma_m=12.0, z_start_pin=None, z_end_pin=None):
    """
    Apply a 1D arc-length Gaussian filter (default sigma = 12.0 m) to raw NMT elevations
    sampled along a densified road/track polyline, eliminating local construction-era NMT
    pits/mounds while preserving macro relief. Optionally pins start/end Z smoothly to
    shared tran:Intersection elevations with zero vertical step.
    """
    n = len(pts)
    z_raw = np.asarray(raw_z, dtype=np.float64)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    if n == 1:
        v = z_start_pin if z_start_pin is not None else (z_end_pin if z_end_pin is not None else float(z_raw[0]))
        return np.array([v], dtype=np.float64)

    # Cumulative arc-length along polyline
    p_arr = np.asarray(pts, dtype=np.float64)
    diffs = np.diff(p_arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(s[-1])

    inv_2s2 = -0.5 / (sigma_m * sigma_m)
    if n <= 450:
        ds = s[:, None] - s[None, :]
        w = np.exp(inv_2s2 * (ds * ds))
        z_sm = (w @ z_raw) / np.maximum(w.sum(axis=1), 1e-12)
    else:
        # Exact sliding window within +/- 3.5*sigma (O(N) fast for multi-km corridors)
        rad = 3.5 * sigma_m
        z_sm = np.empty(n, dtype=np.float64)
        left = 0
        right = 0
        for i in range(n):
            si = s[i]
            while left < i and si - s[left] > rad:
                left += 1
            while right + 1 < n and s[right + 1] - si <= rad:
                right += 1
            ds_win = s[left:right + 1] - si
            w_win = np.exp(inv_2s2 * (ds_win * ds_win))
            z_sm[i] = float(np.dot(w_win, z_raw[left:right + 1]) / max(float(w_win.sum()), 1e-12))

    # Smoothly pin endpoints to shared tran:Intersection elevation (exact at s=0 and s=L!)
    if total_len > 1e-6 and (z_start_pin is not None or z_end_pin is not None):
        u = s / total_len
        if z_start_pin is not None:
            dz0 = float(z_start_pin) - float(z_sm[0])
            g0 = np.exp(inv_2s2 * (s * s)) * (1.0 - u)
            z_sm = z_sm + g0 * dz0
        if z_end_pin is not None:
            dz1 = float(z_end_pin) - float(z_sm[-1])
            d_end = total_len - s
            g1 = np.exp(inv_2s2 * (d_end * d_end)) * u
            z_sm = z_sm + g1 * dz1

    return z_sm


def fit_junction_plane(sample_pts_z, max_slope=0.06):
    """
    Compute a shared, bump-free smoothed elevation function z(e, n) for a merged
    tran:Intersection apron from the smoothed Z values of all incoming branches.
    Uses a constant shared average for compact junctions (< 18 m) and a slope-clamped
    linear plane for large multi-carriageway sloped junctions.
    """
    if not sample_pts_z:
        return lambda e, n: 85.0
    arr = np.asarray(sample_pts_z, dtype=np.float64)
    e0 = float(arr[:, 0].mean())
    n0 = float(arr[:, 1].mean())
    z0 = float(arr[:, 2].mean())
    de = arr[:, 0] - e0
    dn = arr[:, 1] - n0
    dz = arr[:, 2] - z0
    span = float(np.hypot(de, dn).max()) if len(arr) > 1 else 0.0
    if len(arr) < 3 or span < 18.0:
        return lambda e, n, _z0=z0: _z0

    A = np.column_stack([de, dn, np.ones(len(arr), dtype=np.float64)])
    try:
        coeff, _, _, _ = np.linalg.lstsq(A, dz, rcond=None)
        a, b, c = float(coeff[0]), float(coeff[1]), float(coeff[2])
        slope = math.hypot(a, b)
        if slope > max_slope and slope > 1e-9:
            scale = max_slope / slope
            a *= scale
            b *= scale
        return lambda e, n, _e0=e0, _n0=n0, _z0=z0 + c, _a=a, _b=b: _z0 + _a * (e - _e0) + _b * (n - _n0)
    except Exception:
        return lambda e, n, _z0=z0: _z0


def sample_polyline_profile_z(pts, z_arr, e, n):
    """Interpolate smoothed elevation Z at point (e, n) by projecting onto nearest polyline segment."""
    m = len(pts)
    if m == 0:
        return 85.0
    if m == 1:
        return float(z_arr[0])
    best_d2 = 1e30
    best_z = float(z_arr[0])
    for i in range(m - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        if l2 < 1e-12:
            t = 0.0
            px, py = ax, ay
        else:
            t = ((e - ax) * vx + (n - ay) * vy) / l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            px, py = ax + t * vx, ay + t * vy
        d2 = (e - px) * (e - px) + (n - py) * (n - py)
        if d2 < best_d2:
            best_d2 = d2
            best_z = float(z_arr[i]) * (1.0 - t) + float(z_arr[i + 1]) * t
    return best_z


def tangent_azimuth_at_point(line, pt):
    """
    Compute tangent direction (dx_E, dy_N) of `line` at closest projection of `pt`,
    and return Three.js Y-rotation angle (radians) so local +X aligns with the corridor!
    """
    d = line.project(pt)
    L = line.length
    d0 = max(0.0, d - 1.5)
    d1 = min(L, d + 1.5)
    if d1 - d0 < 0.1:
        p0, p1 = line.coords[0], line.coords[-1]
        dx, dn = p1[0] - p0[0], p1[1] - p0[1]
    else:
        p0, p1 = line.interpolate(d0), line.interpolate(d1)
        dx, dn = p1.x - p0.x, p1.y - p0.y
    # Compass azimuth in degrees (0=North, 90=East)
    az_deg = (math.degrees(math.atan2(dx, dn)) + 360.0) % 360.0
    # In Three.js (x = +E, z = -N), rotating local +X by rotY gives (cos(rotY), 0, -sin(rotY))
    # Setting cos(rotY) ~ dx and -sin(rotY) ~ -dn => rotY = atan2(dn, dx)
    rot_y = math.atan2(dn, dx)
    return rot_y, round(az_deg, 1)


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
