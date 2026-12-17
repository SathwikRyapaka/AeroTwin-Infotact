"""
AeroTwin v0.2 - dataset generator (curved airfoil blade + convective hot-gas boundary)

Pipeline
  1. Build a 3D tetrahedral mesh of an extruded NACA-4420-like blade (gmsh)
  2. Solve the transient 3D heat equation with the Finite Element Method (scikit-fem)
     -> this is our numerical "ground truth" (stand-in for CFD/thermal solver)
  3. Sample the files a PINN needs: collocation, surface (Robin BC), initial, sensors
  4. Export validation set, viewer mesh for the dashboard, config, preview plot
  5. Run self-checks (mesh convergence)

Run:  python generate_dataset_v02.py
"""
import json
import os
import time
import numpy as np
import gmsh
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import qmc
from scipy.interpolate import LinearNDInterpolator
from skfem import MeshTet, Basis, FacetBasis, ElementTetP1, BilinearForm, LinearForm
from skfem.helpers import dot, grad

import blade_physics as bp

SEED = 42
rng = np.random.default_rng(SEED)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)

DT = 0.025            # solver time step [s]  (Crank-Nicolson, 2nd order)
STORE_EVERY = 4       # store a frame every 4 steps -> 0.1 s
MESH_FINE = 0.0015    # m
MESH_COARSE = 0.0025  # m (only for convergence check)


# ----------------------------------------------------------------------------------------
# 1. MESH
# ----------------------------------------------------------------------------------------
def build_mesh(hmax):
    up, lo = bp.airfoil_outline(120)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("blade")
    occ = gmsh.model.occ
    le = occ.addPoint(up[0, 0], up[0, 1], 0)
    pu = [le] + [occ.addPoint(x, y, 0) for x, y in up[1:]]
    pl = [le] + [occ.addPoint(x, y, 0) for x, y in lo[1:]]
    cu, cl = occ.addSpline(pu), occ.addSpline(pl)
    te = occ.addLine(pu[-1], pl[-1])
    loop = occ.addCurveLoop([cl, -te, -cu])
    surf = occ.addPlaneSurface([loop])
    occ.extrude([(2, surf)], 0, 0, bp.SPAN)
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", hmax)
    gmsh.option.setNumber("Mesh.MeshSizeMin", hmax / 3)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20)
    gmsh.model.mesh.generate(3)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = coords.reshape(-1, 3)
    order = np.argsort(tags)
    tags, coords = tags[order], coords[order]
    idx = {int(t): i for i, t in enumerate(tags)}
    etypes, etags, enodes = gmsh.model.mesh.getElements(3)
    tets = enodes[list(etypes).index(4)].reshape(-1, 4)
    tets = np.vectorize(idx.get)(tets)
    gmsh.finalize()
    # keep only nodes that belong to tets, re-index
    used = np.unique(tets)
    remap = -np.ones(len(coords), int)
    remap[used] = np.arange(len(used))
    return MeshTet(coords[used].T.copy(), remap[tets].T.copy())


# ----------------------------------------------------------------------------------------
# 2. FEM SOLVE
#    rho*cp*M dT/dt + (k*K + H) T = b(t),   b(t) = b_amb + ramp(t) * b_hot
# ----------------------------------------------------------------------------------------
def facet_groups(mesh):
    bf = mesh.boundary_facets()
    c = mesh.p[:, mesh.facets[:, bf]].mean(axis=1)       # facet centroids
    zc = c[2]
    tol = 1e-9
    root = bf[zc < tol]
    tip = bf[zc > bp.SPAN - tol]
    lat = bf[(zc >= tol) & (zc <= bp.SPAN - tol)]
    return {0: lat, 1: root, 2: tip}


def solve(mesh, verbose=True):
    elem = ElementTetP1()
    basis = Basis(mesh, elem)

    @BilinearForm
    def mass(u, v, w):
        return u * v

    @BilinearForm
    def lap(u, v, w):
        return dot(grad(u), grad(v))

    M = mass.assemble(basis)
    Kmat = lap.assemble(basis)
    n = basis.N
    H = sp.csr_matrix((n, n))
    b_amb = np.zeros(n)
    b_hot = np.zeros(n)
    groups = facet_groups(mesh)
    for sid, facets in groups.items():
        fb = FacetBasis(mesh, elem, facets=facets)

        def hh(w, sid=sid):
            return bp.h_coef(w.x[0], sid)

        @BilinearForm
        def robin(u, v, w, hh=hh):
            return hh(w) * u * v

        @LinearForm
        def amb(v, w, hh=hh):
            return hh(w) * bp.T_AMBIENT * v

        @LinearForm
        def hot(v, w, hh=hh, sid=sid):
            peak = bp.T_gas_peak(w.x[2])
            return hh(w) * (peak - bp.T_AMBIENT) * (1.0 if sid != 1 else 0.0) * v

        H = H + robin.assemble(fb)
        b_amb += amb.assemble(fb)
        b_hot += hot.assemble(fb)

    C = bp.RHO * bp.CP * M
    A = bp.K * Kmat + H
    theta = 0.5
    lhs = (C / DT + theta * A).tocsc()
    rhs_mat = (C / DT - (1 - theta) * A).tocsr()
    lu = spla.splu(lhs)

    nsteps = int(round(bp.T_END / DT))
    T = np.full(n, bp.T_INIT)
    frames, times = [T.copy()], [0.0]
    t = 0.0
    for s in range(1, nsteps + 1):
        t_new = s * DT
        b_old = b_amb + float(bp.ramp(t)) * b_hot
        b_new = b_amb + float(bp.ramp(t_new)) * b_hot
        T = lu.solve(rhs_mat @ T + theta * b_new + (1 - theta) * b_old)
        t = t_new
        if s % STORE_EVERY == 0:
            frames.append(T.copy())
            times.append(t)
    if verbose:
        print("  nodes=%d tets=%d frames=%d  T range at end: %.1f - %.1f K"
              % (n, mesh.t.shape[1], len(frames), frames[-1].min(), frames[-1].max()))
    return basis, np.array(times), np.array(frames), groups


# ----------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------
def save_csv(name, header, arr):
    np.savetxt(os.path.join(OUT, name), arr, delimiter=",", header=",".join(header),
               comments="", fmt="%.7g")


def outward_normals(mesh, facet_ids):
    """Triangle vertex coords, outward unit normals and areas for the given boundary facets."""
    tri = mesh.facets[:, facet_ids]                       # (3, nf) node ids
    P = mesh.p[:, tri]                                    # (3, 3, nf)
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    nrm = np.cross(e1.T, e2.T)
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    tet = mesh.f2t[0, facet_ids]
    cen_tet = mesh.p[:, mesh.t[:, tet]].mean(axis=1).T
    cen_f = P.mean(axis=1).T
    flip = np.einsum("ij,ij->i", nrm, cen_f - cen_tet) < 0
    nrm[flip] *= -1
    return P, nrm, area


# ----------------------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------------------
t0 = time.time()
print("[1/5] meshing + solving (fine mesh h=%.1f mm)" % (MESH_FINE * 1e3))
mesh = build_mesh(MESH_FINE)
basis, times, frames, groups = solve(mesh)
X = mesh.p.T                                              # (N,3)
N = len(X)

# ---- surface/boundary info
all_bf = np.concatenate([groups[0], groups[1], groups[2]])
sid_of_facet = np.concatenate([np.full(len(groups[s]), s) for s in (0, 1, 2)])
P, nrm, area = outward_normals(mesh, all_bf)
bnd_nodes = np.unique(mesh.facets[:, all_bf])

print("[2/5] sampling training files")
# ---- collocation points (quasi-random, inside the curved blade)
x0, x1, y0, y1, z0, z1 = bp.bbox()
N_COLL = 30000
sob = qmc.Sobol(d=4, scramble=True, seed=SEED).random(2 ** 17)
cand = np.column_stack([x0 + sob[:, 0] * (x1 - x0), y0 + sob[:, 1] * (y1 - y0),
                        z0 + sob[:, 2] * (z1 - z0), sob[:, 3] * bp.T_END])
cand = cand[bp.inside_blade(cand[:, 0], cand[:, 1])]
coll = cand[:N_COLL]
assert len(coll) == N_COLL
save_csv("collocation_points.csv", ["x", "y", "z", "t"], coll)

# ---- surface (Robin / convective boundary) points
N_SURF = 9000
prob = area / area.sum()
pick = rng.choice(len(area), size=N_SURF, p=prob)
r1, r2 = rng.random(N_SURF), rng.random(N_SURF)
flipb = r1 + r2 > 1
r1[flipb], r2[flipb] = 1 - r1[flipb], 1 - r2[flipb]
pts = (P[:, 0, pick] + r1 * (P[:, 1, pick] - P[:, 0, pick]) + r2 * (P[:, 2, pick] - P[:, 0, pick])).T
ts = rng.random(N_SURF) * bp.T_END
sid = sid_of_facet[pick]
hv = bp.h_coef(pts[:, 0], sid)
tg = bp.T_gas(pts[:, 0], pts[:, 2], ts, sid)
save_csv("surface_points.csv",
         ["x", "y", "z", "t", "nx", "ny", "nz", "h", "T_gas", "surface_id"],
         np.column_stack([pts, ts, nrm[pick], hv, tg, sid]))

# ---- initial condition points
N_IC = 5000
sob3 = qmc.Sobol(d=3, scramble=True, seed=SEED + 1).random(2 ** 14)
ic = np.column_stack([x0 + sob3[:, 0] * (x1 - x0), y0 + sob3[:, 1] * (y1 - y0), z0 + sob3[:, 2] * (z1 - z0)])
ic = ic[bp.inside_blade(ic[:, 0], ic[:, 1])][:N_IC]
save_csv("initial_condition_points.csv", ["x", "y", "z", "t", "T"],
         np.column_stack([ic, np.zeros(len(ic)), np.full(len(ic), bp.T_INIT)]))

# ---- sensors: 40 interior + 20 surface thermocouple locations, 20 readings each
interior_nodes = np.setdiff1d(np.arange(N), bnd_nodes)
s_int = rng.choice(interior_nodes, 40, replace=False)
s_surf = rng.choice(bnd_nodes, 20, replace=False)
sens_nodes = np.concatenate([s_int, s_surf])
loc_type = np.array([0] * 40 + [1] * 20)                  # 0 interior, 1 surface
frame_ids = np.round(np.linspace(0.5, bp.T_END, 20) / (DT * STORE_EVERY)).astype(int)
NOISE = 2.0
rows = []
for sidx, (nid, lt) in enumerate(zip(sens_nodes, loc_type)):
    for fi in frame_ids:
        Ttrue = frames[fi, nid]
        rows.append([sidx, *X[nid], times[fi], Ttrue + rng.normal(0, NOISE), lt])
save_csv("sensor_data.csv", ["sensor_id", "x", "y", "z", "t", "T_measured", "on_surface"], np.array(rows))

print("[3/5] validation + viewer files")
# ---- validation set (answer key): every mesh node, 11 times (every 1 s)
vf = np.round(np.arange(0, bp.T_END + 1e-9, 1.0) / (DT * STORE_EVERY)).astype(int)
vrows = [np.column_stack([X, np.full(N, times[fi]), frames[fi]]) for fi in vf]
save_csv("validation_nodes.csv", ["x", "y", "z", "t", "T_true"], np.vstack(vrows))
np.savez_compressed(os.path.join(OUT, "fem_solution_full.npz"), nodes=X, tets=mesh.t.T,
                    times=times, T=frames.astype(np.float32))

# ---- viewer mesh for the Three.js team: surface triangles + temperature frames every 0.5 s
tri_nodes = mesh.facets[:, all_bf].T
vmap = -np.ones(N, int)
vmap[bnd_nodes] = np.arange(len(bnd_nodes))
vf2 = np.round(np.arange(0, bp.T_END + 1e-9, 0.5) / (DT * STORE_EVERY)).astype(int)
viewer = {
    "units": "metres", "description": "Blade surface mesh for 3D dashboard. T[i] is the temperature of every vertex at times[i].",
    "vertices": np.round(X[bnd_nodes], 6).tolist(),
    "faces": vmap[tri_nodes].tolist(),
    "times": [float(times[i]) for i in vf2],
    "T": [np.round(frames[i][bnd_nodes], 1).tolist() for i in vf2],
}
with open(os.path.join(OUT, "mesh_surface_viewer.json"), "w") as f:
    json.dump(viewer, f, separators=(",", ":"))

print("[4/5] preview plot")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
interp = [LinearNDInterpolator(X, frames[np.argmin(abs(times - tt))]) for tt in (0.5, 2.0, 5.0, 10.0)]
gx, gy = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 120))
zmid = 0.6 * bp.SPAN
inside = bp.inside_blade(gx, gy)
fig, axs = plt.subplots(2, 2, figsize=(11, 6), constrained_layout=True)
vmin, vmax = bp.T_INIT, float(frames[-1].max())
for ax, f_, tt in zip(axs.ravel(), interp, (0.5, 2.0, 5.0, 10.0)):
    Tm = f_(gx, gy, np.full_like(gx, zmid))
    Tm = np.where(inside, Tm, np.nan)
    im = ax.pcolormesh(gx * 1e3, gy * 1e3, Tm, cmap="inferno", vmin=vmin, vmax=vmax, shading="auto")
    ax.set_title("t = %.1f s  (cross-section at 60%% span)" % tt)
    ax.set_aspect("equal"); ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
fig.colorbar(im, ax=axs, label="Temperature [K]")
fig.savefig(os.path.join(OUT, "preview_cross_section.png"), dpi=130)

print("[5/5] config + convergence check")
# ---- mesh convergence: coarse solution interpolated onto fine nodes vs fine solution
mesh_c = build_mesh(MESH_COARSE)
basis_c, times_c, frames_c, _ = solve(mesh_c, verbose=False)
conv = {}
for tt in (2.0, 5.0, 10.0):
    fi = int(np.argmin(abs(times - tt)))
    Tc = LinearNDInterpolator(mesh_c.p.T, frames_c[fi])(X)
    ok = ~np.isnan(Tc)
    d = np.abs(Tc[ok] - frames[fi][ok])
    conv[str(tt)] = {"mean_abs_diff_K": float(d.mean()), "max_abs_diff_K": float(d.max()),
                     "rel_L2": float(np.linalg.norm(Tc[ok] - frames[fi][ok]) / np.linalg.norm(frames[fi][ok]))}
    print("  t=%4.1fs  coarse(%d nodes) vs fine(%d nodes): mean %.2f K, max %.2f K, relL2 %.2e"
          % (tt, mesh_c.p.shape[1], N, d.mean(), d.max(), conv[str(tt)]["rel_L2"]))

T_SCALE = 1000.0
config = {
    "version": "0.2",
    "seed": SEED,
    "pde": "rho*cp*dT/dt = k*(T_xx+T_yy+T_zz)",
    "robin_bc": "k*dT/dn + h(x)*(T - T_gas(x,z,t)) = 0   (n = outward normal)   [file: surface_points.csv]",
    "initial_condition": "T = %.0f K everywhere at t=0" % bp.T_INIT,
    "material": {"name": "Inconel 718 (approx.)", "k": bp.K, "rho": bp.RHO, "cp": bp.CP, "alpha": bp.ALPHA},
    "geometry": {"type": "NACA 4420-like extruded airfoil", "chord_m": bp.CHORD, "span_m": bp.SPAN,
                 "max_thickness_m": bp.NACA_T * bp.CHORD, "bbox_xyz_m": [x0, x1, y0, y1, z0, z1]},
    "environment": {"T_end_s": bp.T_END, "ramp_time_s": bp.RAMP_TIME, "T_gas_peak_K": "1100 + 300*exp(-((z/span-0.6)/0.25)^2)",
                    "h_lateral": "1000 + 1500*exp(-(x/chord)/0.10)  W/m2K", "h_root": bp.H_ROOT,
                    "root_gas_K": bp.T_AMBIENT, "surface_ids": {"0": "lateral airfoil surface", "1": "root z=0 (cooled)", "2": "tip z=span (hot)"}},
    "solver": {"method": "FEM P1 tetrahedra + Crank-Nicolson", "dt_s": DT, "frame_every_s": DT * STORE_EVERY,
               "nodes": int(N), "tets": int(mesh.t.shape[1]), "convergence_check_vs_coarse_mesh": conv},
    "files": {"collocation_points.csv": N_COLL, "surface_points.csv": N_SURF,
              "initial_condition_points.csv": len(ic), "sensor_data.csv": len(rows),
              "validation_nodes.csv": int(N * len(vf)), "mesh_surface_viewer.json": "surface mesh + 21 temperature frames"},
    "noise_std_K": NOISE,
    "normalisation": {"x,y,z,t": "scale each to [0,1] using bbox_xyz_m and T_end_s", "T": "T_nd=(T-300)/%.0f" % T_SCALE,
                      "warning": "When inputs/T are scaled, rescale the PDE/BC coefficients accordingly."},
    "suggested_pinn": {"hidden": [128, 128, 128, 128], "activation": "tanh (or sin / Fourier features)",
                       "optimizer": "Adam 1e-3 -> L-BFGS", "loss_weights": {"pde": 1, "robin_bc": 10, "ic": 10, "data": 10},
                       "inverse_task": "make k trainable; true k = %.1f" % bp.K},
}
with open(os.path.join(OUT, "config.json"), "w") as f:
    json.dump(config, f, indent=2)
print("done in %.0f s. Files in %s" % (time.time() - t0, OUT))
