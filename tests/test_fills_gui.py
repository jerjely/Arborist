"""Fill in the window: compute from the stack + SWC, lower the threshold live, save, then SNT's .traces fill."""
import gzip
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import napari
import pandas as pd
import tifffile
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QMessageBox
from scipy.ndimage import gaussian_filter

from arborist import fills as F
from arborist import storage
from arborist.gui import SCMorphWidget, dock_widget
from arborist.swc import Neuron

answers = []
QMessageBox.question = staticmethod(lambda *a, **k: answers.pop(0) if answers else QMessageBox.Yes)
SHOT = os.path.join(os.path.dirname(__file__), "shots")
os.makedirs(SHOT, exist_ok=True)
tmp = tempfile.mkdtemp()
os.environ["ARBORIST_STORAGE_ROOT"] = os.path.join(tmp, "_storage")

# a small filled cell: soma + two dendrites + an axon, in a 2-channel stack (fill in channel 2)
vox = (0.65, 0.22, 0.22)
Z, Y, X = 30, 300, 320
rng = np.random.default_rng(1)
cell = np.zeros((Z, Y, X), np.float32)
yy, xx = np.mgrid[0:Y, 0:X] * vox[1]
soma = np.array([35.0, 33.0, 9.0])
rows, nid = [[1, 1, *soma, 4.0, -1]], 1
for end, t in (([66.0, 20.0, 12.0], 3), ([8.0, 58.0, 7.0], 3), ([40.0, 62.0, 10.0], 2)):
    P = soma + np.linspace(0, 1, 120)[:, None] * (np.array(end) - soma)
    parent = 1
    for k, (x, y, z) in enumerate(P):
        zi = int(round(z / vox[0]))
        cell[zi, ((yy - y) ** 2 + (xx - x) ** 2) < 0.7 ** 2] = 1
        if k % 4 == 0:
            nid += 1; rows.append([nid, t, x, y, z, 0.6, parent]); parent = nid
zz = np.arange(Z)[:, None, None] * vox[0]
cell[((xx[None] - soma[0]) ** 2 + (yy[None] - soma[1]) ** 2 + (zz - soma[2]) ** 2) < 4.0 ** 2] = 1
fillch = (250 + 3500 * gaussian_filter(cell, (0.6, 1, 1)) / 0.6 + rng.normal(0, 30, cell.shape)).clip(0, 4095)
other = (400 + rng.normal(0, 60, cell.shape)).clip(0, 4095)
stack = np.stack([other, fillch], axis=1).astype(np.uint16)          # Z, C, Y, X
side = os.path.join(tmp, "2026.01.01_Demo_Patch_cells", "Section 1", "Left")
os.makedirs(side)
cp = os.path.join(side, "day_cell_63x_Stitch.tif")
tifffile.imwrite(cp, stack, imagej=True, resolution=(1 / vox[2], 1 / vox[1]),
                 metadata={"axes": "ZCYX", "spacing": vox[0], "unit": "um"})
swc = os.path.join(side, "day_cell_63x_Stitch.swc")
Neuron(pd.DataFrame(rows, columns=Neuron.COLS)).write(swc)

v = napari.Viewer(title="Arborist test", show=True)
v.window._qt_window.resize(1500, 950)
w = SCMorphWidget(v)
dock_widget(v, w)
e = w.add_stack(cp, "cell")
w._load_swc(e, swc)
w.tabs.setCurrentIndex(3)

# compute (automatic channel must find channel 2)
w.cmb_fill_src.setCurrentIndex(0)
w.sp_fill_thr.setValue(0.03)
w.make_fill()
QApplication.processEvents()
assert getattr(e, "fill", None) is not None, w.lbl_fill.text()
assert e.fill.info["channel"] == 1, e.fill.info
n_full = len(e.fill_shown.zyx)
assert "fill" in e.layers and e.layers["fill"] in v.layers
lay = e.layers["fill"]
mid = int(round(soma[2] / vox[0]))
plane = np.asarray(lay.data[mid])
assert (plane == F.SOMA).sum() > 50 and (plane == F.DEND).sum() > 20, np.unique(plane, return_counts=True)
print(w.lbl_fill.text())
v.dims.set_point(0, soma[2])
v.screenshot(os.path.join(SHOT, "fill_preview.png"), canvas_only=False)

# lowering the threshold redraws at once (no new search), raising it asks for Make fill
w.sp_fill_thr.setValue(0.01)
QApplication.processEvents()
assert len(e.fill_shown.zyx) < n_full and e.fill is not e.fill_shown
w.sp_fill_thr.setValue(0.05)
assert "Make fill" in w.lbl_fill.text()
w.sp_fill_thr.setValue(0.02)
n_shown = len(e.fill_shown.zyx)

# save: files next to the cell, database sees them
w.save_fill()
for n in ("soma.tif", "dendrites.tif", "axon.tif", "day_cell_63x_Stitch_recon.tif", "day_cell_63x_Stitch_fill.json"):
    assert os.path.exists(storage.read(os.path.join(side, n))), n
rec = tifffile.imread(storage.read(F.recon_path(cp)))
assert rec.shape == (Z, Y, X) and (rec > 0).sum() == n_shown
assert np.array_equal(rec[tuple(e.fill_shown.zyx.T)], stack[:, 1][tuple(e.fill_shown.zyx.T)])
print("saved:", w.lbl_fill.text().split("Saved:")[-1])

# saving again: 'No' keeps the existing reconstruction and writes ..._arborist_recon.tif
answers[:] = [QMessageBox.No]
w.save_fill()
assert os.path.exists(storage.read(os.path.splitext(cp)[0] + "_arborist_recon.tif"))

# SNT's fill from a .traces file next to the cell
nodes = e.fill.zyx[e.fill.g <= 0.015]
with gzip.open(os.path.join(side, "day_cell_63x_Stitch.traces"), "wt") as fh:
    fh.write(f'<?xml version="1.0"?>\n<tracings>\n<samplespacing x="{vox[2]}" y="{vox[1]}" z="{vox[0]}" units="um"/>\n'
             f'<imagesize width="{X}" height="{Y}" depth="{Z}"/>\n'
             '<fill id="0" frompaths="0" volume="1" metric="reciprocal-intensity-scaled" threshold="0.015">\n')
    for i, (z, y, x) in enumerate(nodes):
        fh.write(f'<node id="{i}" x="{x}" y="{y}" z="{z}" distance="0.001" status="closed"/>\n')
    fh.write('</fill>\n</tracings>\n')
w.cmb_fill_src.setCurrentIndex(1)
w.make_fill()
assert e.fill.source == "traces" and len(e.fill.zyx) == len(nodes), (e.fill.source, len(e.fill.zyx), len(nodes))
assert "SNT" in w.lbl_fill.text()

# Database: "Fills from SNT…" makes the fill images of cells that have an SNT fill but no images
for n in ("soma.tif", "dendrites.tif", "axon.tif"):
    os.remove(storage.read(os.path.join(side, n)))
rec_before = os.path.getmtime(storage.read(F.recon_path(cp)))
w.db.ed_root.setText(tmp)
w.db.rescan(True)
row = next(r for r in w.db.rows if r.get("cell") == cp)
assert not row.get("fills"), row.get("fills")
w.db.fills_from_snt()
row = next(r for r in w.db.rows if r.get("cell") == cp)
assert set(row.get("fills") or {}) >= {"soma", "dendrites"}, row.get("fills")
assert os.path.getmtime(storage.read(F.recon_path(cp))) == rec_before, "existing reconstruction must be kept"
print("database batch:", w.status.text())

# Database: select the row and make a computed fill without opening the cell
for n in ("soma.tif", "dendrites.tif", "axon.tif"):
    os.remove(storage.read(os.path.join(side, n)))
w.db.rescan(True)
i = next(k for k in range(w.db.tbl.rowCount())
         if w.db.tbl.item(k, 0) is not None and w.db.tbl.item(k, 0).data(Qt.UserRole) == row["key"])
w.db.tbl.selectRow(i)
assert [r["cell"] for r in w.db.selected_rows()] == [cp]
res = w.db.make_fills(ask=False, source="compute", threshold=0.02, recon="never")
assert res and res[0][1], res
row = next(r for r in w.db.rows if r.get("cell") == cp)
assert set(row.get("fills") or {}) == {"soma", "dendrites", "axon"}, row.get("fills")
import json
meta = json.load(open(storage.read(os.path.splitext(cp)[0] + "_fill.json")))
assert meta["source"] == "computed" and abs(meta["threshold"] - 0.02) < 1e-9 and meta["channel"] == 1, meta
print("database, selected row:", res[0][2])

# a .traces made on another image is refused
with gzip.open(os.path.join(side, "day_cell_63x_Stitch.traces"), "wt") as fh:
    fh.write('<?xml version="1.0"?>\n<tracings>\n<samplespacing x="0.2" y="0.2" z="1"/>\n'
             '<imagesize width="999" height="999" depth="9"/>\n<fill id="0" threshold="1">\n'
             '<node id="0" x="1" y="1" z="1" distance="0"/>\n</fill>\n</tracings>\n')
before = e.fill
w.make_fill()
assert e.fill is before and "another image" in w.lbl_fill.text()
v.close()
shutil.rmtree(tmp, ignore_errors=True)
print("FILLS GUI OK")
