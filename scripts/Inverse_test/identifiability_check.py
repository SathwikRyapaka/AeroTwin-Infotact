"""Identifiability pre-check for the inverse problem (K0, K1) on dataset v0.3.
Question: do the sensor readings change by more than the noise when K0 or K1 change?
Method: re-run the forward FEM solver with perturbed K0 / K1, take central-difference
sensitivities at the sensor points, then compute a Fisher-information (Cramer-Rao) lower
bound on the standard error of K0 and K1 for each sensor count and noise level.
"""
import os, json, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "generate_dataset_v03.py")).read().split("mesh = build_mesh(0.0015)")[0]
g = {"__file__": os.path.join(HERE, "generate_dataset_v03.py")}; exec(src, g)
mat, solve, build_mesh = g["mat"], g["solve"], g["build_mesh"]
K0T, K1T = 11.4, 0.016
D0, D1 = 0.10 * K0T, 0.5 * K1T                       # +-10 % on K0, +-50 % on K1
cache = os.path.join(HERE, "results", "solves.npz")
mesh = build_mesh(0.0015); X = mesh.p.T
runs = {"base": (K0T, K1T), "K0p": (K0T + D0, K1T), "K0m": (K0T - D0, K1T),
        "K1p": (K0T, K1T + D1), "K1m": (K0T, K1T - D1)}
done = dict(np.load(cache)) if os.path.exists(cache) else {}
for name, (a, b) in runs.items():
    if name in done: continue
    mat.K0, mat.K1 = a, b
    _, F, _ = solve(mesh); done[name] = F.astype(np.float32)
    np.savez(cache, **done); print("solved", name, flush=True)
    if name != "base" and len(done) < len(runs): pass
if len(done) < len(runs): sys.exit("run again to finish the remaining solves")

s = pd.read_csv(os.path.join(HERE, "data", "sensors_60_noise00K.csv"))
node = cKDTree(X).query(s[["x", "y", "z"]].values)[1]
fi = np.round(s["t"].values / 0.1).astype(int)
read = lambda F: F[fi, node].astype(float)
S0 = (read(done["K0p"]) - read(done["K0m"])) / (2 * D0)     # dT/dK0  (K per W/mK)
S1 = (read(done["K1p"]) - read(done["K1m"])) / (2 * D1)     # dT/dK1
sid = s["sensor_id"].values
out = {"rms_change_K": {"K0_plus10pct": float(np.sqrt(np.mean((read(done['K0p']) - read(done['base']))**2))),
                        "K1_plus50pct": float(np.sqrt(np.mean((read(done['K1p']) - read(done['base']))**2)))},
       "max_change_K": {"K0_plus10pct": float(np.abs(read(done['K0p']) - read(done['base'])).max()),
                        "K1_plus50pct": float(np.abs(read(done['K1p']) - read(done['base'])).max())},
       "cramer_rao": {}}
for ns in (5, 10, 30, 60):
    m = sid < ns
    J = np.column_stack([S0[m], S1[m]])
    for sigma in (2.0, 10.0):
        F2 = J.T @ J / sigma**2
        C = np.linalg.inv(F2)
        sd = np.sqrt(np.diag(C))
        sd0_only = sigma / np.sqrt((S0[m]**2).sum())
        out["cramer_rao"][f"{ns}_sensors_{int(sigma)}K"] = {
            "K0_std_alone_pct": float(100 * sd0_only / K0T),
            "K0_std_with_K1_unknown_pct": float(100 * sd[0] / K0T),
            "K1_std_with_K0_unknown_pct": float(100 * sd[1] / K1T),
            "corr_K0_K1": float(C[0, 1] / (sd[0] * sd[1]))}
json.dump(out, open(os.path.join(HERE, "results", "identifiability.json"), "w"), indent=2)
print(json.dumps(out, indent=1))
