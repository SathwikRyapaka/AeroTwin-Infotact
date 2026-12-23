"""AeroTwin v0.3: v0.2 geometry and gas boundary + k(T), cp(T).
PDE: rho*cp(T)*T_t = div(k(T) grad T) = k(T)*lap(T) + K1*|grad T|^2
BC : k(T)*dT/dn + h*(T - T_gas) = 0"""
import json, os
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.stats import qmc
from scipy.interpolate import LinearNDInterpolator
from skfem import FacetBasis, ElementTetP1, BilinearForm, LinearForm
import blade_physics as bp, material as mat
from mesh_utils import build_mesh, facet_groups, outward_normals

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)

def solve(mesh, dt=0.025, constant=False):
    X, tet = mesh.p.T, mesh.t.T
    n = len(X)
    E = X[tet[:, 1:]] - X[tet[:, :1]]
    V = np.abs(np.linalg.det(E)) / 6
    G = np.linalg.inv(E).transpose(0, 2, 1)                  # grads of nodes 1..3
    G = np.concatenate([-G.sum(1, keepdims=True), G], 1)
    Se = V[:, None, None] * np.einsum("eid,ejd->eij", G, G)
    Me = V[:, None, None] / 20 * (np.ones((4, 4)) + np.eye(4))
    I, J = np.repeat(tet, 4, 1).ravel(), np.tile(tet, 4).ravel()
    asm = lambda Ae: sp.csr_matrix((Ae.ravel(), (I, J)), shape=(n, n))
    H = sp.csr_matrix((n, n)); ba = np.zeros(n); bh = np.zeros(n)
    for sid, f in facet_groups(mesh).items():
        fb = FacetBasis(mesh, ElementTetP1(), facets=f)
        h = lambda w, sid=sid: bp.h_coef(w.x[0], sid)
        H = H + BilinearForm(lambda u, v, w, h=h: h(w) * u * v).assemble(fb)
        ba += LinearForm(lambda v, w, h=h: h(w) * bp.T_AMBIENT * v).assemble(fb)
        if sid != 1:
            bh += LinearForm(lambda v, w, h=h: h(w) * (bp.T_gas_peak(w.x[2]) - bp.T_AMBIENT) * v).assemble(fb)
    T = np.full(n, bp.T_INIT); old = T.copy()
    frames, times, q_in, stored = [T.copy()], [0.0], 0.0, 0.0
    every = int(round(0.1 / dt))
    for s in range(1, int(round(bp.T_END / dt)) + 1):
        t0, t1 = (s - 1) * dt, s * dt
        Tm = (1.5 * T - 0.5 * old)[tet].mean(1)              # midpoint estimate
        if constant: Tm = np.full_like(Tm, 300.0)
        C = asm(mat.RHO * mat.cp_of_T(Tm)[:, None, None] * Me)
        A = asm(mat.k_of_T(Tm)[:, None, None] * Se) + H
        b = ba + 0.5 * float(bp.ramp(t0) + bp.ramp(t1)) * bh
        lhs = C / dt + 0.5 * A
        new, info = spla.cg(lhs, (C / dt - 0.5 * A) @ T + b, x0=2 * T - old, rtol=1e-10,
                            M=sp.diags(1 / lhs.diagonal()))
        assert info == 0
        stored += np.sum(C @ (new - T)); q_in += dt * np.sum(b - H @ (0.5 * (T + new)))
        old, T = T, new
        if s % every == 0: frames.append(T.copy()); times.append(t1)
    return np.array(times), np.array(frames), abs(stored - q_in) / abs(q_in)

def csv(name, head, a):
    np.savetxt(os.path.join(OUT, name), a, delimiter=",", header=head, comments="", fmt="%.7g")

mesh = build_mesh(0.0015); X = mesh.p.T; N = len(X)
times, F, energy = solve(mesh)
print("nodes", N, "Tmax", F.max(), "energy err", energy)

# checks
_, Fdt, _ = solve(mesh, dt=0.05)
_, Fc, _ = solve(mesh, constant=True)
mc = build_mesh(0.0025); _, Fm, _ = solve(mc)
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
checks = {"energy_balance_rel_error": float(energy), "timestep_rel_L2_t2s": rel(Fdt[20], F[20]),
          "mesh_rel_L2": {}, "v02_vs_v03_t10": None}
for i in (20, 50, 100):
    v = LinearNDInterpolator(mc.p.T, Fm[i])(X); ok = ~np.isnan(v)
    checks["mesh_rel_L2"][str(times[i])] = rel(v[ok], F[i][ok])
d = np.abs(F[100] - Fc[100])
checks["v02_vs_v03_t10"] = {"mean_abs_K": float(d.mean()), "max_abs_K": float(d.max()), "max_abs_K_t2": float(np.abs(F[20]-Fc[20]).max())}
ref = "/home/claude/repo/datasets/Datasetv02/fem_solution_full.npz"
if os.path.exists(ref):
    r = np.load(ref)
    if r["T"].shape == Fc.shape: checks["constant_property_run_vs_published_v02"] = rel(Fc, r["T"])
print(json.dumps(checks, indent=1))

# training files
x0, x1, y0, y1, z0, z1 = bp.bbox()
def inside(d, n, seed):
    s = qmc.Sobol(d=d, scramble=True, seed=seed).random(2 ** 17)
    c = s * ([x1-x0, y1-y0, z1-z0] + [bp.T_END] * (d-3)) + ([x0, y0, z0] + [0] * (d-3))
    return c[bp.inside_blade(c[:, 0], c[:, 1])][:n]
csv("collocation_points.csv", "x,y,z,t", inside(4, 30000, 42))
ic = inside(3, 5000, 43)
csv("initial_condition_points.csv", "x,y,z,t,T", np.column_stack([ic, 0*ic[:, 0], 0*ic[:, 0] + 300]))
g = facet_groups(mesh); bf = np.concatenate([g[0], g[1], g[2]])
sid = np.concatenate([np.full(len(g[s]), s) for s in (0, 1, 2)])
P, nrm, area = outward_normals(mesh, bf)
p = rng.choice(len(area), 9000, p=area/area.sum())
a, b = rng.random(9000), rng.random(9000); f = a + b > 1; a[f], b[f] = 1-a[f], 1-b[f]
pts = (P[:, 0, p] + a*(P[:, 1, p]-P[:, 0, p]) + b*(P[:, 2, p]-P[:, 0, p])).T
ts = rng.random(9000) * bp.T_END
csv("surface_points.csv", "x,y,z,t,nx,ny,nz,h,T_gas,surface_id", np.column_stack(
    [pts, ts, nrm[p], bp.h_coef(pts[:, 0], sid[p]), bp.T_gas(pts[:, 0], pts[:, 2], ts, sid[p]), sid[p]]))

# sensors: nested sets (5 in 10 in 30 in 60), 3 noise levels
bn = np.unique(mesh.facets[:, bf])
si = rng.choice(np.setdiff1d(np.arange(N), bn), 40, replace=False); ss = rng.choice(bn, 20, replace=False)
order = [v for i in range(20) for v in ((si[2*i], 0), (si[2*i+1], 0), (ss[i], 1))]
fr = np.round(np.linspace(0.5, 10, 20) / 0.1).astype(int)
unit = rng.standard_normal((60, 20))
for noise in (0, 2, 10):
    rows = np.array([[j, *X[nid], times[i], F[i, nid] + noise*unit[j, k], lt]
                     for j, (nid, lt) in enumerate(order) for k, i in enumerate(fr)])
    for ns in (5, 10, 30, 60):
        csv(f"sensors_{ns:02d}_noise{noise:02d}K.csv", "sensor_id,x,y,z,t,T_measured,on_surface", rows[:ns*20])

vf = range(0, 101, 10)
csv("validation_nodes.csv", "x,y,z,t,T_true", np.vstack([np.column_stack([X, np.full(N, times[i]), F[i]]) for i in vf]))
tri = mesh.facets[:, bf].T; vm = -np.ones(N, int); vm[bn] = np.arange(len(bn))
json.dump({"units": "metres", "vertices": np.round(X[bn], 6).tolist(), "faces": vm[tri].tolist(),
           "times": times[::5].tolist(), "T": np.round(F[::5][:, bn], 1).tolist()},
          open(os.path.join(OUT, "mesh_surface_viewer.json"), "w"), separators=(",", ":"))
json.dump({"version": "0.3",
  "pde": "rho*cp(T)*T_t = k(T)*(T_xx+T_yy+T_zz) + K1*(T_x^2+T_y^2+T_z^2)",
  "robin_bc": "k(T)*dT/dn + h*(T-T_gas) = 0", "material": {"K0": 11.4, "K1": 0.016, "CP0": 435, "CP1": 0.2, "rho": 8190},
  "scaling": {"L_ref_m": 0.01, "t_ref_s": 10, "T": "(T-300)/1000", "note": "one common length for all axes"},
  "inverse_task": "make K0 and K1 trainable; true 11.4 and 0.016", "checks": checks},
  open(os.path.join(OUT, "config.json"), "w"), indent=2)
