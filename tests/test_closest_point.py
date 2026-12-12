"""closest_point: same answer as trimesh's exact search, on regular and irregular meshes, near and far."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import trimesh

from arborist.surface import closest_point

rng = np.random.default_rng(0)


def grid_mesh(nx, ny, jitter=0.0, stretch=1.0):
    x, y = np.meshgrid(np.arange(nx) * 3.0 * stretch, np.arange(ny) * 3.0)
    z = 4 * np.sin(x / 25) + 3 * np.cos(y / 18)
    V = np.column_stack([x.ravel(), y.ravel(), z.ravel()]) + rng.normal(0, jitter, (nx * ny, 3))
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    F = np.vstack([np.column_stack([i, i + 1, i + nx]), np.column_stack([i + 1, i + nx + 1, i + nx])])
    return trimesh.Trimesh(V, F, process=False)


cases = {"regular": grid_mesh(40, 30), "jittered": grid_mesh(40, 30, 0.8), "long thin triangles": grid_mesh(30, 30, 0.3, 9.0)}
# a mesh with a few huge triangles next to many small ones
m = grid_mesh(30, 30)
big = trimesh.Trimesh([[-400, -300, 0], [-1, -300, 0], [-1, 300, 2], [-400, 300, 5]], [[0, 1, 2], [0, 2, 3]], process=False)
cases["mixed sizes"] = trimesh.util.concatenate([m, big])
for name, mesh in cases.items():
    lo, hi = mesh.bounds
    P = np.vstack([rng.uniform(lo - 5, hi + 5, (1500, 3)),                        # near and on the mesh
                   rng.uniform(lo - [30, 30, 300], hi + [30, 30, 300], (1500, 3))])  # far above / below / beside
    c0, d0, t0 = trimesh.proximity.closest_point(mesh, P)
    c1, d1, t1 = closest_point(mesh, P)
    assert np.allclose(d0, d1, atol=1e-9), (name, np.abs(d0 - d1).max())
    assert np.allclose(c0, c1, atol=1e-6) or np.allclose(np.linalg.norm(c1 - P, axis=1), d0, atol=1e-9), name
    # the returned triangle really contains the closest point
    cp = trimesh.triangles.closest_point(mesh.triangles[t1], c1)
    assert np.abs(cp - c1).max() < 1e-6, name
    print(f"{name}: identical to the exact search ({len(mesh.faces)} triangles)")

# the case that used to fail: a big tracing far below a fine mesh (memory error / minutes)
mesh = grid_mesh(110, 90)
P = np.column_stack([rng.uniform(0, 320, 30000), rng.uniform(0, 260, 30000), rng.uniform(-260, -40, 30000)])
t = time.time()
c, d, tri = closest_point(mesh, P)
dt = time.time() - t
sub = slice(0, 30000, 60)
assert np.allclose(d[sub], trimesh.proximity.closest_point(mesh, P[sub])[1], atol=1e-9)
print(f"30,000 points 40-260 um from a {len(mesh.faces)}-triangle surface: {dt:.1f} s")
assert dt < 60
assert closest_point(mesh, np.zeros((0, 3)))[1].shape == (0,)
print("CLOSEST POINT OK")
