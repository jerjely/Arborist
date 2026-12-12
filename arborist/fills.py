"""Fills of a traced cell ("Fill Out", as in SNT): which voxels of the 63x stack belong to the neuron.

Two sources:

* ``read_traces_fill`` - the fill already made in SNT and saved in the ``.traces`` file (exact copy).
* ``compute_fill``     - a new fill from the stack and the tracing (SWC), with SNT's own algorithm:
  every traced point is a seed; Dijkstra's search spreads into neighbouring voxels, a step into a voxel
  costing ``step length (um) / brightness`` with brightness scaled to 0..255 between the image minimum and
  maximum ("Reciprocal" cost); a voxel belongs to the fill when the cheapest way to it from the tracing
  costs at most ``threshold``. Through the brightest voxels a step costs 1/255 per um, so a fill can never
  reach further than ``threshold * 255`` um from the tracing - the stack is therefore processed in slabs
  around the tracing and never loaded whole.

Each fill voxel also gets the compartment of the tracing it was reached from (soma / axon / dendrite),
so ``write_outputs`` can save ``soma.tif`` / ``dendrites.tif`` / ``axon.tif`` (z-projections used by the
database preview) and ``<cell>_recon.tif`` (the fill as a 3D stack, zero outside the cell).
"""
from __future__ import annotations

import gzip
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

SOMA, AXON, DEND = 1, 2, 3
PART_NAMES = {SOMA: "soma", AXON: "axon", DEND: "dendrites"}
# SWC type -> compartment of the fill (apical counts as dendrite, the AIS as axon, untagged as dendrite)
SWC_TO_PART = {1: SOMA, 2: AXON, 3: DEND, 4: DEND, 7: AXON, 0: DEND}
CONST_8 = 255.0                     # SNT's Reciprocal cost: brightness scaled to 0..255
FUDGE = 1e-6
DEFAULT_THRESHOLD = 0.03            # SNT's usual value for the Reciprocal cost


@dataclass
class Fill:
    zyx: np.ndarray                  # (N, 3) int32 voxel indices in the full stack
    g: np.ndarray                    # (N,) float32 search distance (SNT's g-score)
    part: np.ndarray                 # (N,) uint8 compartment (SOMA / AXON / DEND)
    shape: tuple                     # (Z, Y, X) of the stack
    voxel: tuple                     # (vz, vy, vx) um
    threshold: float                 # voxels with g <= threshold are in the fill
    searched_to: float               # the search went this far: any threshold up to it needs no recomputing
    source: str = "computed"         # "computed" or "traces"
    value: np.ndarray | None = None  # (N,) image value at each voxel (for the recon stack), if read
    info: dict = field(default_factory=dict)

    def mask(self, threshold=None):
        t = self.threshold if threshold is None else threshold
        return self.g <= t + 1e-12

    def at(self, threshold):
        """The same fill at another threshold (<= searched_to), without searching again."""
        m = self.mask(threshold)
        return Fill(self.zyx[m], self.g[m], self.part[m], self.shape, self.voxel, float(threshold),
                    self.searched_to, self.source, None if self.value is None else self.value[m], dict(self.info))

    def volume_um3(self, threshold=None):
        return float(self.mask(threshold).sum() * np.prod(self.voxel))

    def counts(self, threshold=None):
        m = self.mask(threshold)
        return {PART_NAMES[k]: int((self.part[m] == k).sum()) for k in PART_NAMES}


# ------------------------------------------------------------------ seeds from the tracing
def tracing_seeds(neuron, voxel, shape):
    """Voxels along every traced segment (and soma node), with their compartment.

    Returns (zyx int32 (N, 3), part uint8 (N,)). Coordinates of the SWC are um from the stack origin."""
    df = neuron.df
    vz, vy, vx = (float(v) for v in voxel)
    step = 0.4 * min(vz, vy, vx)
    xyz = df[["x", "y", "z"]].to_numpy(float)
    types = df["type"].to_numpy(int)
    idx = {int(i): k for k, i in enumerate(df["id"].to_numpy(int))}
    pts, parts = [xyz], [np.array([SWC_TO_PART.get(int(t), DEND) for t in types], np.uint8)]
    for k, p in enumerate(df["parent"].to_numpy(int)):
        j = idx.get(int(p))
        if j is None:
            continue
        a, b = xyz[j], xyz[k]
        n = int(np.ceil(np.linalg.norm(b - a) / step))
        if n > 1:
            t = np.linspace(0, 1, n + 1)[1:-1, None]
            pts.append(a + t * (b - a))
            parts.append(np.full(len(t), SWC_TO_PART.get(int(types[k]), DEND), np.uint8))
    P = np.concatenate(pts)
    part = np.concatenate(parts)
    zyx = np.round(np.column_stack([P[:, 2] / vz, P[:, 1] / vy, P[:, 0] / vx])).astype(np.int64)
    ok = np.all((zyx >= 0) & (zyx < np.asarray(shape)), axis=1)
    zyx, part = zyx[ok], part[ok]
    # one seed per voxel; where compartments meet the soma wins, then the axon
    order = np.lexsort((np.where(part == SOMA, 0, np.where(part == AXON, 1, 2)),))
    zyx, part = zyx[order], part[order]
    lin = np.ravel_multi_index(zyx.T, shape)
    _, first = np.unique(lin, return_index=True)
    return zyx[first].astype(np.int32), part[first]



def soma_relabel(zyx, part, neuron, voxel):
    """Voxels inside a soma node's radius are soma (a soma traced as one point with a radius, whose
    dendrites start at its centre, would otherwise be claimed by the dendrite seeds)."""
    if neuron is None or not len(neuron) or not len(zyx):
        return part
    df = neuron.df
    s = df[(df["type"] == 1) & (df["radius"] > 0)]
    if not len(s):
        return part
    P = zyx.astype(float) * np.asarray(voxel, float)            # z, y, x um
    part = part.copy()
    for x, y, z, r in s[["x", "y", "z", "radius"]].to_numpy(float):
        inside = ((P[:, 0] - z) ** 2 + (P[:, 1] - y) ** 2 + (P[:, 2] - x) ** 2) <= r * r
        part[inside] = SOMA
    return part

# ------------------------------------------------------------------ the search (SNT's filler)
def _search_py(img, seeds, seed_part, vz, vy, vx, lo, hi, thr):
    """Reference implementation of SNT's FillerThread (pure Python; used when numba is missing)."""
    import heapq
    Z, Y, X = img.shape
    dist = {}
    best = {}
    heap = []
    for (z, y, x), p in zip(seeds, seed_part):
        key = (int(z) * Y + int(y)) * X + int(x)
        if key not in best:
            best[key] = (0.0, int(p))
            heapq.heappush(heap, (0.0, key, int(p)))
    nb = [(dz, dy, dx, np.sqrt((dz * vz) ** 2 + (dy * vy) ** 2 + (dx * vx) ** 2))
          for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dz or dy or dx]
    scale = CONST_8 / max(hi - lo, 1e-12)
    while heap:
        g, key, p = heapq.heappop(heap)
        if key in dist:
            continue
        dist[key] = (g, p)
        z, r = divmod(key, Y * X)
        y, x = divmod(r, X)
        for dz, dy, dx, d in nb:
            zz, yy, xx = z + dz, y + dy, x + dx
            if not (0 <= zz < Z and 0 <= yy < Y and 0 <= xx < X):
                continue
            k2 = (zz * Y + yy) * X + xx
            if k2 in dist:
                continue
            v = (float(img[zz, yy, xx]) - lo) * scale
            c = 1.0 / (FUDGE if v <= 0 else min(v, CONST_8))
            g2 = g + d * c
            if g2 > thr:
                continue
            old = best.get(k2)
            if old is None or g2 < old[0]:
                best[k2] = (g2, p)
                heapq.heappush(heap, (g2, k2, p))
    keys = np.fromiter(dist.keys(), np.int64, len(dist))
    vals = np.array(list(dist.values()), np.float64).reshape(-1, 2)
    return keys, vals[:, 0], vals[:, 1].astype(np.uint8)


_NUMBA = None


def _search_numba():
    global _NUMBA
    if _NUMBA is not None:
        return _NUMBA or None
    try:
        import numba
        from numba import njit, types
        from numba.typed import Dict
    except Exception:
        _NUMBA = False
        return None
    import heapq

    @njit(cache=True)
    def search(img, seeds, seed_part, vz, vy, vx, lo, hi, thr):
        Z, Y, X = img.shape
        nbd = np.empty((26, 4))
        n = 0
        for dz in range(-1, 2):
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if dz == 0 and dy == 0 and dx == 0:
                        continue
                    nbd[n, 0] = dz; nbd[n, 1] = dy; nbd[n, 2] = dx
                    nbd[n, 3] = np.sqrt((dz * vz) ** 2 + (dy * vy) ** 2 + (dx * vx) ** 2)
                    n += 1
        scale = 255.0 / max(hi - lo, 1e-12)
        best = Dict.empty(key_type=types.int64, value_type=types.float64)
        done = Dict.empty(key_type=types.int64, value_type=types.int64)
        heap = [(0.0, np.int64(0), np.int64(0))]
        heap.pop()
        for i in range(seeds.shape[0]):
            key = (np.int64(seeds[i, 0]) * Y + seeds[i, 1]) * X + seeds[i, 2]
            if key not in best:
                best[key] = 0.0
                heapq.heappush(heap, (0.0, key, np.int64(seed_part[i])))
        out_k = []
        out_g = []
        out_p = []
        while len(heap) > 0:
            g, key, p = heapq.heappop(heap)
            if key in done:
                continue
            done[key] = 1
            out_k.append(key); out_g.append(g); out_p.append(p)
            z = key // (Y * X)
            r = key - z * Y * X
            y = r // X
            x = r - y * X
            for j in range(26):
                zz = z + np.int64(nbd[j, 0]); yy = y + np.int64(nbd[j, 1]); xx = x + np.int64(nbd[j, 2])
                if zz < 0 or zz >= Z or yy < 0 or yy >= Y or xx < 0 or xx >= X:
                    continue
                k2 = (zz * Y + yy) * X + xx
                if k2 in done:
                    continue
                v = (np.float64(img[zz, yy, xx]) - lo) * scale
                if v <= 0:
                    v = 1e-6
                elif v > 255.0:
                    v = 255.0
                g2 = g + nbd[j, 3] / v
                if g2 > thr:
                    continue
                if k2 in best and best[k2] <= g2:
                    continue
                best[k2] = g2
                heapq.heappush(heap, (g2, k2, p))
        ko = np.empty(len(out_k), np.int64); go = np.empty(len(out_k)); po = np.empty(len(out_k), np.uint8)
        for i in range(len(out_k)):
            ko[i] = out_k[i]; go[i] = out_g[i]; po[i] = out_p[i]
        return ko, go, po

    _NUMBA = search
    return search


def search(img, seeds, seed_part, voxel, lo, hi, thr, use_numba=True):
    """Fill search on one block: returns (linear index in the block, g, compartment) of every voxel with
    g <= thr. Exactly SNT's FillerThread with the Reciprocal cost (26 neighbours, step lengths in um)."""
    vz, vy, vx = (float(v) for v in voxel)
    seeds = np.ascontiguousarray(seeds, np.int64)
    seed_part = np.ascontiguousarray(seed_part, np.int64)
    if not len(seeds):
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.uint8)
    fn = _search_numba() if use_numba else None
    if fn is not None:
        return fn(np.ascontiguousarray(img), seeds, seed_part, vz, vy, vx, float(lo), float(hi), float(thr))
    return _search_py(img, seeds, seed_part, vz, vy, vx, float(lo), float(hi), float(thr))


# ------------------------------------------------------------------ stack helpers
def _plane(data, c, z):
    a = data[c, z]
    return np.asarray(a.compute() if hasattr(a, "compute") else a)


def image_range(data, channel, sample_planes=24):
    """(min, max) of one channel, as SNT uses for its cost. Reads a spread of whole planes (max of a
    filled cell is in its brightest planes, which a spread of planes finds well enough)."""
    Z = data.shape[1]
    zs = np.unique(np.linspace(0, Z - 1, min(Z, sample_planes)).round().astype(int))
    lo, hi = np.inf, -np.inf
    for z in zs:
        p = _plane(data, channel, int(z))
        lo = min(lo, float(p.min())); hi = max(hi, float(p.max()))
    return lo, hi


def pick_channel(neuron, data, voxel):
    from .morphometry import pick_fill_channel
    try:
        return int(pick_fill_channel(neuron, data, voxel))
    except Exception:
        return 0


def compute_fill(data, voxel, neuron, threshold=DEFAULT_THRESHOLD, channel=None, image_min_max=None,
                 slab_planes=24, progress=None, use_numba=True):
    """New fill of the cell from the stack ``data`` (C, Z, Y, X; may be lazy) and its tracing.

    Exactly SNT's Fill Out with the Reciprocal cost at ``threshold``, computed slab by slab: a slab of
    ``slab_planes`` planes is searched together with the planes within the fill's reach above and below
    it, cropped to the part of the image within reach of the tracing, and keeps the voxels of its own
    planes. Since no fill voxel is further than ``threshold * 255`` um from the tracing, the result is the
    same as one search over the whole stack."""
    t0 = time.time()
    C, Z, Y, X = data.shape
    shape = (Z, Y, X)
    if channel is None:
        channel = pick_channel(neuron, data, voxel)
    seeds, seed_part = tracing_seeds(neuron, voxel, shape)
    if not len(seeds):
        raise ValueError("The tracing does not lie inside the image (check the voxel size).")
    lo, hi = image_min_max if image_min_max is not None else image_range(data, channel)
    reach = float(threshold) * CONST_8                              # um
    mz = int(np.ceil(reach / voxel[0])) + 1
    my = int(np.ceil(reach / voxel[1])) + 1
    mx = int(np.ceil(reach / voxel[2])) + 1
    zyx_all, g_all, p_all, v_all = [], [], [], []
    zmin, zmax = int(seeds[:, 0].min()), int(seeds[:, 0].max())
    starts = list(range(max(0, zmin - mz), min(Z, zmax + mz + 1), slab_planes))
    for si, z0 in enumerate(starts):
        z1 = min(z0 + slab_planes, Z)
        a, b = max(0, z0 - mz), min(Z, z1 + mz)
        sel = (seeds[:, 0] >= a) & (seeds[:, 0] < b)
        if not sel.any():
            continue
        s = seeds[sel]
        y0, y1 = max(0, int(s[:, 1].min()) - my), min(Y, int(s[:, 1].max()) + my + 1)
        x0, x1 = max(0, int(s[:, 2].min()) - mx), min(X, int(s[:, 2].max()) + mx + 1)
        if progress:
            progress(f"Filling planes {z0 + 1}-{z1} of {Z} (block {si + 1}/{len(starts)})…")
        block = np.stack([_plane(data, channel, z)[y0:y1, x0:x1] for z in range(a, b)])
        keys, g, p = search(block, s - np.array([a, y0, x0]), seed_part[sel], voxel, lo, hi, threshold,
                            use_numba=use_numba)
        bz, by, bx = np.unravel_index(keys, block.shape)
        keep = (bz + a >= z0) & (bz + a < z1)
        zyx_all.append(np.column_stack([bz[keep] + a, by[keep] + y0, bx[keep] + x0]).astype(np.int32))
        g_all.append(g[keep].astype(np.float32)); p_all.append(p[keep].astype(np.uint8))
        v_all.append(block[bz[keep], by[keep], bx[keep]])
    zyx = np.concatenate(zyx_all) if zyx_all else np.zeros((0, 3), np.int32)
    part = soma_relabel(zyx, np.concatenate(p_all) if p_all else np.zeros(0, np.uint8), neuron, voxel)
    fill = Fill(zyx, np.concatenate(g_all) if g_all else np.zeros(0, np.float32), part, shape, tuple(map(float, voxel)),
                float(threshold), float(threshold), "computed",
                np.concatenate(v_all) if v_all else np.zeros(0, data.dtype),
                dict(channel=int(channel), image_min=float(lo), image_max=float(hi), seconds=time.time() - t0,
                     metric="Reciprocal"))
    return fill


# ------------------------------------------------------------------ the fill saved by SNT
def read_traces(path):
    """Paths and fills of an SNT .traces file (gzipped or plain XML).

    Returns dict(spacing=(vz, vy, vx), shape=(Z, Y, X) or None, paths=[dict(id, swctype, zyx)],
    fills=[dict(threshold, metric, frompaths, zyx (int32), g (float32))])."""
    import xml.etree.ElementTree as ET
    with open(path, "rb") as fh:
        head = fh.read(2)
    opener = gzip.open if head == b"\x1f\x8b" else open
    spacing, shape, paths, fills = (1.0, 1.0, 1.0), None, [], []
    cur_path, cur_pts, cur_fill, cur_nodes = None, [], None, []
    with opener(path, "rb") as fh:
        for ev, el in ET.iterparse(fh, events=("start", "end")):
            tag = el.tag
            if ev == "start":
                if tag == "path":
                    cur_path, cur_pts = dict(id=int(el.get("id", -1)), swctype=int(el.get("swctype", 0) or 0)), []
                elif tag == "fill":
                    cur_fill, cur_nodes = dict(threshold=float(el.get("threshold", "nan")),
                                               metric=el.get("metric", ""), frompaths=el.get("frompaths", "")), []
                continue
            if tag == "samplespacing":
                spacing = (float(el.get("z", 1)), float(el.get("y", 1)), float(el.get("x", 1)))
            elif tag == "imagesize":
                shape = (int(el.get("depth", 1)), int(el.get("height", 0)), int(el.get("width", 0)))
            elif tag == "point" and cur_path is not None:
                cur_pts.append((int(el.get("z", 0)), int(el.get("y", 0)), int(el.get("x", 0))))
            elif tag == "path" and cur_path is not None:
                cur_path["zyx"] = np.array(cur_pts, np.int32).reshape(-1, 3)
                paths.append(cur_path); cur_path = None
            elif tag == "node" and cur_fill is not None:
                cur_nodes.append((int(el.get("z", 0)), int(el.get("y", 0)), int(el.get("x", 0)),
                                  float(el.get("distance", 0.0))))
            elif tag == "fill" and cur_fill is not None:
                a = np.array(cur_nodes, np.float64).reshape(-1, 4)
                cur_fill["zyx"] = a[:, :3].astype(np.int32)
                cur_fill["g"] = a[:, 3].astype(np.float32)
                fills.append(cur_fill); cur_fill = None
            el.clear()
    return dict(spacing=spacing, shape=shape, paths=paths, fills=fills)


_HAS_FILL = {}


def traces_has_fill(path):
    """Does the .traces file hold a fill? (reads until the first <fill>; remembered per file version,
    since big files on a USB stick take seconds to read)."""
    try:
        st = os.stat(path)
        key = (os.path.normcase(os.path.abspath(path)), st.st_mtime_ns, st.st_size)
    except OSError:
        return False
    if key not in _HAS_FILL:
        _HAS_FILL[key] = _scan_for_fill(path)
    return _HAS_FILL[key]


def has_traces(cell_path):
    """Is there any .traces file next to the cell? (no file is opened)"""
    try:
        return any(f.lower().endswith(".traces") and not f.startswith("._")
                   for f in os.listdir(os.path.dirname(cell_path)))
    except OSError:
        return False


def _scan_for_fill(path):
    try:
        with open(path, "rb") as fh:
            head = fh.read(2)
        opener = gzip.open if head == b"\x1f\x8b" else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if "<fill" in line:
                    return True
    except Exception:
        return False
    return False


def read_traces_fill(path, neuron=None, voxel=None):
    """The fill saved in an SNT .traces file, exactly as SNT made it (all its fills merged: a voxel is in
    the fill when its distance is within that fill's threshold, which reproduces SNT's volume). The
    compartment of each voxel comes from the nearest traced point of ``neuron`` (the SWC, which has the
    soma / axon / dendrite tags) or, without it, from the path types in the .traces file."""
    tr = read_traces(path)
    if not tr["fills"]:
        raise ValueError("This .traces file has no fill - make one in SNT (Fill Out) or compute one here.")
    vox = tuple(float(v) for v in (voxel if voxel is not None else tr["spacing"]))
    keep = {}
    for f in tr["fills"]:
        m = f["g"] <= f["threshold"] + 1e-12
        z = f["zyx"][m]; g = f["g"][m] / max(f["threshold"], 1e-12)     # relative: 1 = that fill's threshold
        for row, gg in zip(map(tuple, z), g):
            if row not in keep or gg < keep[row]:
                keep[row] = gg
    zyx = np.array(list(keep.keys()), np.int32).reshape(-1, 3)
    g = np.fromiter(keep.values(), np.float32, len(keep))
    shape = tr["shape"] or tuple((zyx.max(axis=0) + 1).tolist())
    part = _parts_from_tracing(zyx, vox, neuron, tr, shape)
    return Fill(zyx, g, part, shape, vox, 1.0, 1.0, "traces", None,
                dict(fills=len(tr["fills"]), thresholds=[f["threshold"] for f in tr["fills"]],
                     metric=tr["fills"][0]["metric"], traces=os.path.basename(path)))


def _parts_from_tracing(zyx, voxel, neuron, tr, shape):
    from scipy.spatial import cKDTree
    vz, vy, vx = voxel
    if neuron is not None and len(neuron):
        seeds, part = tracing_seeds(neuron, voxel, shape)
        P = seeds.astype(float) * [vz, vy, vx]
    else:
        pts = [p for p in tr["paths"] if len(p.get("zyx", []))]
        if not pts:
            return np.full(len(zyx), DEND, np.uint8)
        P = np.concatenate([p["zyx"] for p in pts]).astype(float) * [vz, vy, vx]
        part = np.concatenate([np.full(len(p["zyx"]), SWC_TO_PART.get(p["swctype"], DEND), np.uint8)
                               for p in pts])
    if not len(P):
        return np.full(len(zyx), DEND, np.uint8)
    _, j = cKDTree(P).query(zyx.astype(float) * [vz, vy, vx])
    return soma_relabel(zyx, part[j].astype(np.uint8), neuron, voxel)


def find_traces(cell_path):
    """The .traces file that belongs to a cell stack (same folder), preferring one with a fill."""
    folder = os.path.dirname(cell_path)
    stem = os.path.splitext(os.path.basename(cell_path))[0].lower()
    try:
        cands = [os.path.join(folder, f) for f in os.listdir(folder)
                 if f.lower().endswith(".traces") and not f.startswith("._")]      # "._x": macOS metadata
    except OSError:
        return None
    if not cands:
        return None
    def score(p):
        n = os.path.basename(p).lower()
        return (stem[:20] in n or n.startswith(stem[:12]), traces_has_fill(p), os.path.getmtime(p))
    return max(cands, key=score)


# ------------------------------------------------------------------ outputs
def recon_path(cell_path):
    return os.path.splitext(cell_path)[0] + "_recon.tif"


def fill_values(fill, data, channel, progress=None):
    """Image values at the fill voxels (read plane by plane; only planes with fill voxels)."""
    if fill.value is not None and len(fill.value) == len(fill.zyx):
        return fill.value
    vals = np.zeros(len(fill.zyx), data.dtype)
    zs = np.unique(fill.zyx[:, 0])
    for i, z in enumerate(zs):
        if progress and i % 10 == 0:
            progress(f"Reading the image for the fill: plane {i + 1}/{len(zs)}…")
        m = fill.zyx[:, 0] == z
        p = _plane(data, channel, int(z))
        vals[m] = p[fill.zyx[m, 1], fill.zyx[m, 2]]
    fill.value = vals
    return vals


def write_outputs(fill, folder, cell_path, data=None, channel=0, recon=True, overwrite=False, progress=None):
    """Save the fill next to the cell:

    * ``soma.tif`` / ``dendrites.tif`` / ``axon.tif`` - z-projections (max) of the image inside each
      compartment's fill (what the database preview and the dendrogram pictures use);
    * ``<cell>_recon.tif`` - the fill as a 3D stack (image value inside the fill, 0 elsewhere), like SNT's
      Fill Out image; zlib-compressed, so mostly-empty stacks stay small;
    * ``<cell>_fill.json`` - how the fill was made.

    Without ``data`` the outputs are binary (255 inside the fill). Returns the list of files written."""
    import tifffile
    from . import storage
    Z, Y, X = fill.shape
    vz, vy, vx = fill.voxel
    if data is not None:
        vals = fill_values(fill, data, channel, progress)
        dtype = data.dtype
    else:
        vals, dtype = np.full(len(fill.zyx), 255, np.uint8), np.uint8
    written = []
    res = (1.0 / vx, 1.0 / vy)
    for k, name in PART_NAMES.items():
        m = fill.part == k
        out = os.path.join(folder, name + ".tif")
        if not m.any():
            continue
        proj = np.zeros((Y, X), dtype)
        np.maximum.at(proj, (fill.zyx[m, 1], fill.zyx[m, 2]), vals[m].astype(dtype))
        tifffile.imwrite(storage.out(out), proj, compression="zlib", resolution=res,
                         metadata={"unit": "um", "axes": "YX"}, imagej=False)
        written.append(out)
    if recon:
        out = recon_path(cell_path)
        if storage.exists(out) and not overwrite:
            out = os.path.splitext(cell_path)[0] + "_arborist_recon.tif"
        if progress:
            progress("Writing the reconstruction stack…")
        order = np.argsort(fill.zyx[:, 0], kind="stable")
        zz = fill.zyx[order, 0]
        bounds = np.searchsorted(zz, np.arange(Z + 1))

        def planes():
            for z in range(Z):
                plane = np.zeros((Y, X), dtype)
                sl = order[bounds[z]:bounds[z + 1]]
                if len(sl):
                    plane[fill.zyx[sl, 1], fill.zyx[sl, 2]] = vals[sl]
                yield plane
        ij = Z * Y * X * np.dtype(dtype).itemsize < 2 ** 32 - 2 ** 25      # ImageJ format: Fiji reads the z step
        tifffile.imwrite(storage.out(out), planes(), shape=(Z, Y, X), dtype=dtype, bigtiff=not ij, imagej=ij,
                         compression="zlib", resolution=res, metadata={"spacing": vz, "unit": "um", "axes": "ZYX"})
        written.append(out)
    meta = {k: v for k, v in fill.info.items() if isinstance(v, (int, float, str, list))}
    meta.update(source=fill.source, threshold=fill.threshold, voxel_um=list(fill.voxel), shape=list(fill.shape),
                voxels=int(len(fill.zyx)), volume_um3=fill.volume_um3(), counts=fill.counts(),
                channel=int(channel), made=time.strftime("%Y-%m-%d %H:%M:%S"))
    jp = os.path.splitext(cell_path)[0] + "_fill.json"
    with open(storage.out(jp), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    written.append(jp)
    return written


def fill_cell(cell_path, swc_path=None, source="auto", threshold=DEFAULT_THRESHOLD, channel=None,
              recon="if-missing", progress=None):
    """Make and save the fill of one cell without opening it (database).

    source: "auto" (the fill saved in SNT's .traces if there is one, else computed), "traces" or "compute".
    recon:  "if-missing" writes ``_recon.tif`` only when the cell has no reconstruction yet; "always" writes
            it (an existing one is kept and the new one saved as ``_arborist_recon.tif``); "never".
    Returns (files written, message)."""
    from .io import load_stack
    from .swc import Neuron
    neuron = Neuron.read(swc_path) if swc_path and os.path.exists(swc_path) else None
    has_tracing = neuron is not None and len(neuron)
    tp = find_traces(cell_path) if source in ("auto", "traces") else None
    use_traces = bool(tp) and traces_has_fill(tp)
    if source == "traces" and not use_traces:
        return [], "no fill saved in a .traces file"
    if not use_traces and not has_tracing:
        return [], "no SWC to fill from"
    st = load_stack(cell_path)
    if use_traces:
        if progress:
            progress(f"reading the SNT fill ({os.path.basename(tp)})…")
        fill = read_traces_fill(tp, neuron=neuron if has_tracing else None, voxel=st.voxel)
        if tuple(fill.shape) != tuple(st.data.shape[1:]):
            return [], f"{os.path.basename(tp)} belongs to an image of another size"
        ch = channel if channel is not None else (pick_channel(neuron, st.data, st.voxel) if has_tracing else 0)
        how = f"SNT fill from {os.path.basename(tp)}"
    else:
        fill = compute_fill(st.data, st.voxel, neuron, threshold=threshold, channel=channel, progress=progress)
        ch = fill.info["channel"]
        how = f"computed, threshold {threshold:.3f}, {fill.info['seconds']:.0f} s"
    folder = os.path.dirname(cell_path)
    has_recon = any("_recon" in f.lower() and f.lower().endswith((".tif", ".tiff")) for f in os.listdir(folder))
    write_recon = recon == "always" or (recon == "if-missing" and not has_recon)
    files = write_outputs(fill, folder, cell_path, data=st.data, channel=ch, recon=write_recon,
                          overwrite=False, progress=progress)
    return files, f"{fill.volume_um3():.0f} um3, {how}"


def fills_from_traces(cell_path, swc_path=None, progress=None):
    """Fill files from the fill saved in the cell's SNT .traces file (kept for older callers)."""
    return fill_cell(cell_path, swc_path, source="traces", progress=progress)
