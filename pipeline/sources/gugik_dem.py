"""GUGiK Digital Elevation Models (NMT PL-EVRF2007-NH full district + 1m NMT/NMPT corridor)."""
import os
import numpy as np

from pipeline.config import NMT_FULL_ASC, NMT_HI_ASC, NMPT_HI_ASC


class RasterGrid:
    def __init__(self, path):
        self.hdr = {}
        data_start = 0
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for i, ln in enumerate(lines[:10]):
            parts = ln.split()
            if len(parts) == 2 and parts[0][0].isalpha():
                self.hdr[parts[0].lower()] = float(parts[1])
                data_start = i + 1
            else:
                break
        self.grid = np.loadtxt(lines[data_start:], dtype=np.float32)
        self.nrows, self.ncols = self.grid.shape
        self.xll = self.hdr["xllcorner"]
        self.yll = self.hdr["yllcorner"]
        self.dx = self.hdr.get("dx", self.hdr.get("cellsize", 5.0))
        self.dy = self.hdr.get("dy", self.hdr.get("cellsize", 5.0))
        self.xur = self.xll + self.ncols * self.dx
        self.yur = self.yll + self.nrows * self.dy

    def contains(self, e, n, margin=2.0):
        return (self.xll + margin <= e <= self.xur - margin) and (self.yll + margin <= n <= self.yur - margin)

    def sample(self, e, n):
        fx = (e - self.xll) / self.dx - 0.5
        fy = self.nrows - 1 - ((n - self.yll) / self.dy - 0.5)
        fx = max(0.0, min(self.ncols - 1.0001, fx))
        fy = max(0.0, min(self.nrows - 1.0001, fy))
        c0, r0 = int(fx), int(fy)
        c1, r1 = min(c0 + 1, self.ncols - 1), min(r0 + 1, self.nrows - 1)
        tx, ty = fx - c0, fy - r0
        g = self.grid
        return float(
            (1 - tx) * (1 - ty) * g[r0, c0]
            + tx * (1 - ty) * g[r0, c1]
            + (1 - tx) * ty * g[r1, c0]
            + tx * ty * g[r1, c1]
        )

    def sample_box_stats(self, e0, n0, e1, n1):
        c0 = max(0, int((e0 - self.xll) / self.dx))
        c1 = min(self.ncols - 1, int((e1 - self.xll) / self.dx))
        r1 = min(self.nrows - 1, int(self.nrows - 1 - (n0 - self.yll) / self.dy))
        r0 = max(0, int(self.nrows - 1 - (n1 - self.yll) / self.dy))
        if r0 > r1:
            r0, r1 = r1, r0
        if c0 > c1:
            c0, c1 = c1, c0
        return self.grid[r0:r1 + 1, c0:c1 + 1]


class GUGiKDEMSource:
    def __init__(self):
        self.nmt = RasterGrid(NMT_FULL_ASC)
        self.nmt_hi = RasterGrid(NMT_HI_ASC) if os.path.exists(NMT_HI_ASC) else None
        self.nmpt_hi = RasterGrid(NMPT_HI_ASC) if os.path.exists(NMPT_HI_ASC) else None

    def sample_nmt(self, e, n):
        if self.nmt_hi is not None and self.nmt_hi.contains(e, n):
            return self.nmt_hi.sample(e, n)
        return self.nmt.sample(e, n)

    def sample_ndsm_point(self, e, n):
        """Return measured (NMPT - NMT) at (e, n) if inside 1m NMPT coverage, else None."""
        if self.nmpt_hi is not None and self.nmt_hi is not None and self.nmpt_hi.contains(e, n, margin=2.0):
            hs = [
                max(0.0, self.nmpt_hi.sample(e + de, n + dn) - self.nmt_hi.sample(e + de, n + dn))
                for de in (-1.5, 0.0, 1.5)
                for dn in (-1.5, 0.0, 1.5)
            ]
            return max(hs)
        return None

    def sample_ndsm_box(self, e0, n0, e1, n1):
        if self.nmpt_hi is not None and self.nmt_hi is not None and self.nmpt_hi.contains(e0, n0) and self.nmpt_hi.contains(e1, n1):
            g = self.nmt_hi.sample_box_stats(e0, n0, e1, n1)
            s = self.nmpt_hi.sample_box_stats(e0, n0, e1, n1)
            if g.shape == s.shape and g.size > 0:
                return np.maximum(0.0, s - g)
        return None

    def build_heightfield(self, e_min, n_min, e_max, n_max, cols=160, rows=120):
        es = np.linspace(e_min, e_max, cols)
        ns = np.linspace(n_min, n_max, rows)
        out = np.empty((rows, cols), dtype=np.float32)
        for r, nv in enumerate(ns):
            for c, ev in enumerate(es):
                out[r, c] = self.nmt.sample(float(ev), float(nv))
        return out
