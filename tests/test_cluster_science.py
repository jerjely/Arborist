"""Clustering: redundancy weighting, evidence for groups (gap test), batch warning, stability, profiles."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd

from arborist import morphometry as M

rng = np.random.default_rng(5)

# ---- feature groups
g = {f: M.feature_group(f) for f in M.DEFAULT_CLUSTER_FEATURES + ["ephys_Tau", "invivo_x", "axon_length_um",
                                                                   "ais_length_um", "dend_mean_diameter_um"]}
assert g["soma_normalized_depth"] == "position" and g["dend_frac_0_25pct"] == "lamination"
assert g["dend_width_major_um"] == "size" and g["dend_vertical_aspect"] == "shape"
assert g["dend_n_branches"] == "branching" and g["ephys_Tau"] == "ephys" and g["invivo_x"] == "in vivo"
assert g["axon_length_um"] == "axon" and g["ais_length_um"] == "AIS" and g["dend_mean_diameter_um"] == "calibre"
assert "other" not in set(g.values()), g

# ---- 1. a redundant property must not outvote a single-column one
# two true types differ in soma depth only; six noisy copies of "branching" carry a different, spurious split
n = 24
typ = np.arange(n) % 2
spur = (np.arange(n) // 2) % 2
t = pd.DataFrame({"cell": [f"c{i}" for i in range(n)],
                  "soma_normalized_depth": 0.2 + 0.5 * typ + rng.normal(0, 0.03, n)})
base = 20 + 25 * spur + rng.normal(0, 1.5, n)
for k, name in enumerate(["dend_n_primary", "dend_n_branch_points", "dend_n_branches", "dend_max_branch_order",
                          "dend_n_tips", "sholl_peak_intersections"]):
    t[name] = base * (1 + 0.2 * k) + rng.normal(0, 1.0, n)
feats = [c for c in t.columns if c != "cell"]
eq = M.cluster_cells(t, feats, 2, weighting="equal", n_null=50)
gr = M.cluster_cells(t, feats, 2, weighting="groups", n_null=50)
assert M.adjusted_rand(eq["labels"], spur) > 0.9, "equal weights: the six branching columns win"
assert set(gr["groups"]) == {"position", "branching"}
w = gr["weights"]
assert abs((w[np.array(gr["groups"]) == "branching"] ** 2).sum() - 1) < 1e-9 and abs(w[0] - 1) < 1e-9
# with group weights depth and branching count the same: the four depth x branching cells separate cleanly
gr4 = M.cluster_cells(t, feats, 4, weighting="groups", n_null=50)
assert M.adjusted_rand(gr4["labels"], typ * 2 + spur) > 0.9
print("redundant columns no longer outvote a single one")

# ---- 2. evidence for groups: structureless data is not called clustered, clear groups are
A = rng.normal(size=(10, 3))
false_alarm = 0
for i in range(40):
    X = rng.normal(size=(20, 3)) @ A.T + 0.4 * rng.normal(size=(20, 10))
    false_alarm += M.structure_test((X - X.mean(0)) / X.std(0), n_null=200, seed=i)["p"] < 0.05
assert false_alarm <= 4, false_alarm
found = right = 0
for i in range(30):
    c = rng.normal(size=(3, 10)) * 2.5
    lab = np.arange(24) % 3
    X = c[lab] + rng.normal(size=(24, 10))
    r = M.structure_test((X - X.mean(0)) / X.std(0), n_null=200, seed=i)
    found += r["p"] < 0.05; right += r["best_k"] == 3
assert found >= 24 and right >= 24, (found, right)
print(f"gap test: {false_alarm}/40 false alarms without groups; 3 real groups found {found}/30, k right {right}/30")
# never more clusters than half the cells
assert max(M.structure_test(rng.normal(size=(7, 5)), n_null=50)["ks"]) == 3

# ---- 3. full pipeline on a table: auto k, profile, influence, stability, log scale
n = 30
typ = np.arange(n) % 3
t = pd.DataFrame({"cell": [f"c{i}" for i in range(n)], "day": [f"2026.0{1 + i % 2}.01_x" for i in range(n)]})
t["soma_normalized_depth"] = np.array([0.15, 0.45, 0.8])[typ] + rng.normal(0, 0.04, n)
t["dend_width_major_um"] = np.array([120, 420, 200])[typ] * np.exp(rng.normal(0, 0.15, n))
t["dendrite_length_um"] = np.array([900, 3500, 1500])[typ] * np.exp(rng.normal(0, 0.2, n))
t["dend_vertical_aspect"] = np.array([1.6, 0.4, 1.0])[typ] + rng.normal(0, 0.1, n)
t["dend_n_branches"] = np.round(np.array([20, 90, 45])[typ] * np.exp(rng.normal(0, 0.2, n)))
t["dend_tortuosity"] = 1.4 + rng.normal(0, 0.05, n)                      # carries nothing
feats = [c for c in t.columns if c not in ("cell", "day")]
res = M.cluster_cells(t, feats, "auto")
assert res["k"] == 3 and M.adjusted_rand(res["labels"], typ) > 0.9, (res["k"], res["structure"]["z"])
assert res["structure"]["p"] < 0.05
assert "dendrite_length_um" in res["logged"] and "soma_normalized_depth" not in res["logged"]
prof = res["profile"].set_index("feature")
assert prof.loc["dend_tortuosity", "eta2"] < 0.3 < 0.8 < prof.loc["soma_normalized_depth", "eta2"]
assert set(res["group_influence"]) == set(res["groups"])
st = M.cluster_stability(res)
assert st["overall"] > 0.9 and st["subset"] == 24 and st["n_subsets"] == 200
# clusters that are cell types do not follow the (alternating) day; clusters that are days do
assert M.association(res["labels"], t["day"].to_numpy())["ari"] < 0.2
b = M.association(np.arange(n) % 2 + 1, t["day"].to_numpy())
assert b["ari"] > 0.99 and b["p"] < 0.01
# labels that match the types are predictable from the features, shuffled ones are not
good = M.label_predictability(res["Zw"], np.array(["a", "b", "c"])[typ])
bad = M.label_predictability(res["Zw"], rng.permutation(np.array(["a", "b", "c"])[typ]))
assert good["accuracy"] > 0.9 and bad["accuracy"] < 0.6, (good, bad)
t["cluster"] = res["labels"]
t["manual_type"] = np.array(["a", "b", "c"])[typ]
figs = M.cluster_figures(t, res)
assert {"dendrogram", "pca", "heatmap", "silhouette", "profile", "stability", "agreement"} <= set(figs), list(figs)
assert res["agreement"]["predict"]["accuracy"] > 0.9 and res["agreement"]["p"] < 0.01

# ---- 4. few cells without structure: an honest "no evidence", not six clusters of one
few = t.iloc[:7].copy()
few[feats] = rng.normal(size=(7, len(feats)))
r7 = M.cluster_cells(few, feats, "auto")
assert r7["structure"]["p"] > 0.05 and r7["k"] <= 3, (r7["k"], r7["structure"]["p"])
print("CLUSTER SCIENCE OK")
