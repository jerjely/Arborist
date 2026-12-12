"""Fills of a traced cell (SNT's Fill Out): exact algorithm, slab processing, synthetic cell, .traces, outputs."""
import gzip
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from arborist import fills as F
from arborist.swc import Neuron

rng = np.random.default_rng(3)

# ---------------------------------------------------------------- 1. numba search == SNT reference (pure Python)
img = (rng.random((9, 30, 34)) * 4000).astype(np.uint16)
img[4, 10:20, 5:30] = 60000                                  # a bright bar
seeds = np.array([[4, 15, 6], [4, 15, 25], [2, 3, 3]])
part = np.array([1, 3, 2])
for thr in (0.004, 0.03, 0.2):
    k1, g1, p1 = F.search(img, seeds, part, (0.65, 0.22, 0.22), 0, 65535, thr, use_numba=True)
    k2, g2, p2 = F.search(img, seeds, part, (0.65, 0.22, 0.22), 0, 65535, thr, use_numba=False)
    o1, o2 = np.argsort(k1), np.argsort(k2)
    assert np.array_equal(k1[o1], k2[o2]), f"voxel sets differ at threshold {thr}"
    assert np.allclose(g1[o1], g2[o2], atol=1e-9), "distances differ"
    assert (g1 <= thr + 1e-12).all() and len(k1) >= len(seeds)
print("search: numba = reference")

# SNT's rule by hand: one step along x into a voxel of value v costs vx * 255/(v-min)... / 255
one = np.zeros((1, 1, 3), np.uint16); one[0, 0, :] = [1000, 51, 255]
k, g, _ = F.search(one, np.array([[0, 0, 0]]), np.array([3]), (1, 1, 0.5), 0, 255, 10.0, use_numba=False)
gd = dict(zip(k.tolist(), g.tolist()))
assert abs(gd[1] - 0.5 / 51) < 1e-12 and abs(gd[2] - (0.5 / 51 + 0.5 / 255)) < 1e-12, gd
print("cost formula = SNT Reciprocal")

# ---------------------------------------------------------------- 2. synthetic filled cell
vox = (0.65, 0.22, 0.22)
Z, Y, X = 44, 420, 460
yy, xx = np.mgrid[0:Y, 0:X] * vox[1]
truth = np.zeros((Z, Y, X), bool)
soma = np.array([50.0, 46.0, 14.0])                          # x, y, z um


def tube(p0, p1, r, label, step=0.3):
    n = int(np.linalg.norm(p1 - p0) / step) + 1
    P = p0 + np.linspace(0, 1, n)[:, None] * (p1 - p0)
    for x, y, z in P:
        z0, z1 = int((z - r) / vox[0]), int((z + r) / vox[0]) + 1
        for zi in range(max(z0, 0), min(z1, Z)):
            dz = zi * vox[0] - z
            rr = r * r - dz * dz
            if rr <= 0:
                continue
            y0, y1 = int((y - r) / vox[1]), int((y + r) / vox[1]) + 2
            x0, x1 = int((x - r) / vox[2]), int((x + r) / vox[2]) + 2
            sub = (yy[y0:y1, x0:x1] - y) ** 2 + (xx[y0:y1, x0:x1] - x) ** 2 <= rr
            truth[zi, y0:y1, x0:x1] |= sub
            lab[zi, y0:y1, x0:x1][sub] = label
    return P


lab = np.zeros((Z, Y, X), np.uint8)
paths = {}
paths["d1"] = tube(soma, np.array([92.0, 30.0, 18.0]), 0.9, 3)
paths["d2"] = tube(soma, np.array([12.0, 80.0, 10.0]), 0.8, 3)
paths["ax"] = tube(soma + [0, 6, 0], np.array([60.0, 88.0, 16.0]), 0.5, 2)
# the soma: an ellipsoid of radius 5 um
zz3 = np.arange(Z)[:, None, None] * vox[0]
sm = ((xx[None] - soma[0]) ** 2 + (yy[None] - soma[1]) ** 2 + ((zz3 - soma[2]) / 0.8) ** 2) <= 5.0 ** 2
truth |= sm; lab[sm] = 1
signal = gaussian_filter(truth.astype(np.float32), (0.6, 1.0, 1.0))
stack = (300 + 3000 * signal / signal.max() + rng.normal(0, 40, truth.shape)).clip(0, 4095).astype(np.uint16)
data = stack[None]                                            # (C, Z, Y, X)

rows, nid = [[1, 1, *soma, 5.0, -1]], 1
for name, P in paths.items():
    parent = 1
    t = 2 if name == "ax" else 3
    for p in P[::3]:
        nid += 1
        rows.append([nid, t, *p, 0.5, parent]); parent = nid
neuron = Neuron(pd.DataFrame(rows, columns=Neuron.COLS))

t0 = time.time()
fill = F.compute_fill(data, vox, neuron, threshold=0.03, channel=0, image_min_max=None, slab_planes=10)
dt = time.time() - t0
inside = truth[tuple(fill.zyx.T)]
cover = truth.sum() and inside.sum() / truth.sum()
from scipy.ndimage import distance_transform_edt
out_um = distance_transform_edt(~truth, sampling=vox)[tuple(fill.zyx.T)]     # 0 inside the cell
print(f"synthetic cell: {len(fill.zyx)} voxels in {dt:.1f} s, covers {cover:.0%} of the cell; "
      f"farthest fill voxel {out_um.max():.2f} um outside it (the blurred edge)")
assert cover > 0.85, cover
assert out_um.max() < 1.0, out_um.max()                      # never into the background
# compartments: voxels of each true compartment mostly get that label
for k, nm in F.PART_NAMES.items():
    t = lab[tuple(fill.zyx.T)] == k
    agree = (fill.part[t] == k).mean()
    print(f"  {nm}: {agree:.0%} labelled correctly")
    assert agree > 0.85, (nm, agree)

# the same fill with one slab covering everything (exact slab processing)
whole = F.compute_fill(data, vox, neuron, threshold=0.03, channel=0, image_min_max=None, slab_planes=1000)
a = np.ravel_multi_index(fill.zyx.T, fill.shape); b = np.ravel_multi_index(whole.zyx.T, whole.shape)
assert np.array_equal(np.sort(a), np.sort(b)), "slab processing changed the fill"
oa, ob = np.argsort(a), np.argsort(b)
assert np.allclose(fill.g[oa], whole.g[ob], atol=1e-6)
print("slabs = one search over the whole stack")

# lower threshold without searching again = a fresh search at that threshold
low = fill.at(0.012)
fresh = F.compute_fill(data, vox, neuron, threshold=0.012, channel=0, image_min_max=None)
assert len(low.zyx) == len(fresh.zyx), (len(low.zyx), len(fresh.zyx))
print("re-threshold without searching = new search")

# background never filled far from the tracing: reach is threshold * 255 um at most
from scipy.spatial import cKDTree
seeds, _ = F.tracing_seeds(neuron, vox, (Z, Y, X))
d, _ = cKDTree(seeds * np.array(vox)).query(fill.zyx * np.array(vox))
assert d.max() <= 0.03 * 255 + 1e-6, d.max()

# ---------------------------------------------------------------- 3. the fill saved in a .traces file (SNT)
tmp = tempfile.mkdtemp()
tp = os.path.join(tmp, "cell.traces")
nodes = list(fill.zyx[:400]) + [np.array([1, 1, 1])]
gs = list(np.linspace(0, 0.02, 400)) + [0.05]               # the last one is above the threshold
with gzip.open(tp, "wt", encoding="utf-8") as fh:
    fh.write('<?xml version="1.0" encoding="UTF-8"?>\n<tracings>\n')
    fh.write(f'  <samplespacing x="{vox[2]}" y="{vox[1]}" z="{vox[0]}" units="microns"/>\n')
    fh.write(f'  <imagesize width="{X}" height="{Y}" depth="{Z}"/>\n')
    fh.write('  <path id="0" swctype="3" name="Path (0)">\n')
    for (z, y, x) in seeds[:50]:
        fh.write(f'    <point x="{x}" y="{y}" z="{z}" xd="{x*vox[2]}" yd="{y*vox[1]}" zd="{z*vox[0]}"/>\n')
    fh.write('  </path>\n')
    fh.write('  <fill id="0" frompaths="0" volume="1" metric="reciprocal-intensity-scaled" threshold="0.03">\n')
    for i, ((z, y, x), g) in enumerate(zip(nodes, gs)):
        fh.write(f'    <node id="{i}" x="{x}" y="{y}" z="{z}" distance="{g}" status="open"/>\n')
    fh.write('  </fill>\n</tracings>\n')
assert F.traces_has_fill(tp)
tf = F.read_traces_fill(tp, neuron=neuron)
assert len(tf.zyx) == 400 and tf.shape == (Z, Y, X), (len(tf.zyx), tf.shape)
assert abs(tf.voxel[0] - vox[0]) < 1e-9
print(".traces fill: nodes within the threshold read, the one beyond left out")

# ---------------------------------------------------------------- 4. outputs, recognised by the database
cell = os.path.join(tmp, "Section 1", "Left", "day_cell_63x_Stitch.tif")
os.makedirs(os.path.dirname(cell))
import tifffile
tifffile.imwrite(cell, stack[:, None], imagej=True, metadata={"axes": "ZCYX", "spacing": vox[0]})
files = F.write_outputs(fill, os.path.dirname(cell), cell, data=data, channel=0)
names = sorted(os.path.basename(f) for f in files)
print("written:", names)
for n in ("soma.tif", "dendrites.tif", "axon.tif", "day_cell_63x_Stitch_recon.tif", "day_cell_63x_Stitch_fill.json"):
    assert n in names, n
rec = tifffile.imread(F.recon_path(cell))
assert rec.shape == (Z, Y, X) and (rec > 0).sum() == len(fill.zyx)
assert np.array_equal(rec[tuple(fill.zyx.T)], stack[tuple(fill.zyx.T)])
assert rec.sum() == stack[tuple(fill.zyx.T)].astype(np.int64).sum()
with tifffile.TiffFile(F.recon_path(cell)) as t:
    assert abs(t.imagej_metadata["spacing"] - vox[0]) < 1e-9
proj = tifffile.imread(os.path.join(os.path.dirname(cell), "dendrites.tif"))
assert proj.shape == (Y, X) and proj.max() > 0
# a second save does not overwrite an existing reconstruction (e.g. SNT's) unless asked
files2 = F.write_outputs(fill, os.path.dirname(cell), cell, data=data, channel=0)
assert any(f.endswith("_arborist_recon.tif") for f in files2)
from arborist import database as dbm
k = dbm.classify_side(os.path.dirname(cell), {})
assert k["recon"] and set(k["fills"]) == {"soma", "dendrites", "axon"}, k
print("database sees the reconstruction and the three fills")
print("FILLS OK")
