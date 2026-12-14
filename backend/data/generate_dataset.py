"""
AeroTwin - Base Dataset Generator (v0.1)
Author: Data & Science module

Generates a physically-consistent synthetic dataset for a 3D transient heat
conduction problem on a simplified turbine-blade slab, using an EXACT analytic
solution as ground truth (so the PINN can be audited against it).

PDE:      dT/dt = alpha * (T_xx + T_yy + T_zz),   alpha = k / (rho * cp)
Domain:   x in [0, Lx] (chord), y in [0, Ly] (thickness), z in [0, Lz] (span)
          t in [0, t_end]
BC:       Dirichlet  T = T_wall on all 6 faces (cooled surfaces)
IC:       T(x,y,z,0) = T_wall + sum_i A_i sin(l*pi*x/Lx) sin(m*pi*y/Ly) sin(n*pi*z/Lz)
Exact:    each mode decays as exp(-alpha * pi^2 * (l^2/Lx^2 + m^2/Ly^2 + n^2/Lz^2) * t)

Run:  python generate_dataset.py
"""
import json
import os
import numpy as np

SEED = 42
rng = np.random.default_rng(SEED)
OUT = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# 1. PHYSICAL PARAMETERS (Inconel 718-like nickel superalloy, SI units)
# ----------------------------------------------------------------------------
P = {
    "material": "Inconel 718 (approx.)",
    "k": 11.4,            # thermal conductivity  [W/(m K)]   <- TRUE value, hidden target for inverse problem
    "rho": 8190.0,        # density               [kg/m^3]
    "cp": 435.0,          # specific heat         [J/(kg K)]
    "Lx": 0.05,           # chord length          [m]
    "Ly": 0.01,           # blade thickness       [m]
    "Lz": 0.10,           # span                  [m]
    "t_end": 10.0,        # simulation window     [s]  (matches 10-second UI slider)
    "T_wall": 300.0,      # boundary temp         [K]
    "noise_std": 2.0,     # sensor noise sigma    [K]
}
P["alpha"] = P["k"] / (P["rho"] * P["cp"])   # thermal diffusivity [m^2/s]

# Initial-condition modes: (l, m, n, amplitude [K])
MODES = [
    (1, 1, 1, 700.0),
    (2, 1, 1, 150.0),
    (1, 1, 2, 120.0),
    (1, 1, 3, 100.0),
    (3, 1, 2, 80.0),
]


def exact_T(x, y, z, t, alpha=None):
    """Exact analytic temperature [K]. All inputs are same-shape arrays."""
    a = P["alpha"] if alpha is None else alpha
    T = np.full_like(x, P["T_wall"], dtype=np.float64)
    for l, m, n, A in MODES:
        lam = np.pi ** 2 * (l**2 / P["Lx"]**2 + m**2 / P["Ly"]**2 + n**2 / P["Lz"]**2)
        T += (A * np.sin(l * np.pi * x / P["Lx"]) * np.sin(m * np.pi * y / P["Ly"])
              * np.sin(n * np.pi * z / P["Lz"]) * np.exp(-a * lam * t))
    return T


def lhs(n, d):
    """Latin Hypercube samples in [0,1]^d."""
    u = (rng.random((n, d)) + np.arange(n)[:, None]) / n
    for j in range(d):
        rng.shuffle(u[:, j])
    return u


def save(name, header, arr):
    np.savetxt(os.path.join(OUT, name), arr, delimiter=",", header=",".join(header),
               comments="", fmt="%.8g")


L = np.array([P["Lx"], P["Ly"], P["Lz"]])

# ----------------------------------------------------------------------------
# 2. COLLOCATION POINTS (physics enforced here - NO temperature labels)
# ----------------------------------------------------------------------------
N_COLL = 20000
u = lhs(N_COLL, 4)
coll = np.column_stack([u[:, :3] * L, u[:, 3] * P["t_end"]])
save("collocation_points.csv", ["x", "y", "z", "t"], coll)

# ----------------------------------------------------------------------------
# 3. BOUNDARY POINTS (Dirichlet: T = T_wall on 6 faces)
# ----------------------------------------------------------------------------
N_BC = 6000
per_face = N_BC // 6
bc = []
for axis in range(3):
    for side in (0.0, 1.0):
        u = lhs(per_face, 4)
        pts = np.column_stack([u[:, :3] * L, u[:, 3] * P["t_end"]])
        pts[:, axis] = side * L[axis]
        bc.append(pts)
bc = np.vstack(bc)
bc = np.column_stack([bc, np.full(len(bc), P["T_wall"])])
save("boundary_points.csv", ["x", "y", "z", "t", "T"], bc)

# ----------------------------------------------------------------------------
# 4. INITIAL-CONDITION POINTS (t = 0)
# ----------------------------------------------------------------------------
N_IC = 4000
u = lhs(N_IC, 3)
ic_xyz = u * L
ic_t = np.zeros(N_IC)
ic_T = exact_T(ic_xyz[:, 0], ic_xyz[:, 1], ic_xyz[:, 2], ic_t)
save("initial_condition_points.csv", ["x", "y", "z", "t", "T"],
     np.column_stack([ic_xyz, ic_t, ic_T]))

# ----------------------------------------------------------------------------
# 5. SENSOR DATA (tiny, noisy, interior) - the ONLY "real-like" data
# ----------------------------------------------------------------------------
N_SENSORS, N_TIMES = 40, 10
u = lhs(N_SENSORS, 3)
sensor_xyz = 0.05 * L + 0.9 * L * u                       # keep away from walls
sensor_t = np.linspace(0.5, P["t_end"], N_TIMES)
rows = []
for sid, (x, y, z) in enumerate(sensor_xyz):
    for t in sensor_t:
        Tt = exact_T(np.array([x]), np.array([y]), np.array([z]), np.array([t]))[0]
        rows.append([sid, x, y, z, t, Tt + rng.normal(0, P["noise_std"])])
sensors = np.array(rows)
save("sensor_data.csv", ["sensor_id", "x", "y", "z", "t", "T_measured"], sensors)

# ----------------------------------------------------------------------------
# 6. VALIDATION / VISUALISATION GRID (ground truth, structured mesh)
#    Also usable by the frontend team as the 'mesh' for the 3D dashboard.
# ----------------------------------------------------------------------------
NX, NY, NZ, NT = 25, 9, 40, 11
xs = np.linspace(0, P["Lx"], NX)
ys = np.linspace(0, P["Ly"], NY)
zs = np.linspace(0, P["Lz"], NZ)
ts = np.linspace(0, P["t_end"], NT)
X, Y, Z, TT = np.meshgrid(xs, ys, zs, ts, indexing="ij")
Tgrid = exact_T(X, Y, Z, TT)
save("validation_grid.csv", ["x", "y", "z", "t", "T_true"],
     np.column_stack([X.ravel(), Y.ravel(), Z.ravel(), TT.ravel(), Tgrid.ravel()]))

# ----------------------------------------------------------------------------
# 7. NORMALISED COPY OF PARAMETERS + CONFIG
# ----------------------------------------------------------------------------
T_scale = 1000.0   # divide T by this (T_nd = (T - T_wall)/T_scale)
config = {
    "version": "0.1-base",
    "seed": SEED,
    "pde": "dT/dt = alpha*(T_xx+T_yy+T_zz)",
    "physical": P,
    "ic_modes_l_m_n_amplitudeK": MODES,
    "sizes": {"collocation": N_COLL, "boundary": len(bc), "initial": N_IC,
              "sensors": N_SENSORS, "sensor_times": N_TIMES,
              "validation_grid": [NX, NY, NZ, NT]},
    "normalisation": {
        "x_scale": P["Lx"], "y_scale": P["Ly"], "z_scale": P["Lz"], "t_scale": P["t_end"],
        "T_offset": P["T_wall"], "T_scale": T_scale,
        "note": "Normalised alpha* = alpha*t_end/Lx^2 etc. - or keep SI and scale inputs to [0,1]."
    },
    "suggested_pinn": {
        "inputs": ["x", "y", "z", "t"], "output": "T",
        "hidden_layers": [128, 128, 128, 128], "activation": "tanh",
        "optimizer": "Adam lr=1e-3 -> L-BFGS finetune",
        "loss_weights": {"pde": 1.0, "bc": 10.0, "ic": 10.0, "data": 10.0},
        "inverse_task": "treat k (or alpha) as a trainable parameter; true alpha = %.4e" % P["alpha"],
    },
}
with open(os.path.join(OUT, "config.json"), "w") as f:
    json.dump(config, f, indent=2)

# ----------------------------------------------------------------------------
# 8. SELF-CHECKS
# ----------------------------------------------------------------------------
bc_err = np.abs(exact_T(bc[:, 0], bc[:, 1], bc[:, 2], bc[:, 3]) - P["T_wall"]).max()
# PDE residual via central finite differences on random interior points
h = np.array([1e-4, 2e-5, 2e-4]); ht = 1e-3
idx = rng.integers(0, N_COLL, 200)
c = coll[idx]; c = c[(c[:, 3] > 0.01) & (c[:, 3] < P["t_end"] - 0.01)]
def f(dx=0, dy=0, dz=0, dt=0):
    return exact_T(c[:, 0] + dx, c[:, 1] + dy, c[:, 2] + dz, c[:, 3] + dt)
Txx = (f(dx=h[0]) - 2 * f() + f(dx=-h[0])) / h[0] ** 2
Tyy = (f(dy=h[1]) - 2 * f() + f(dy=-h[1])) / h[1] ** 2
Tzz = (f(dz=h[2]) - 2 * f() + f(dz=-h[2])) / h[2] ** 2
Tt = (f(dt=ht) - f(dt=-ht)) / (2 * ht)
res = np.abs(Tt - P["alpha"] * (Txx + Tyy + Tzz))
print("alpha = %.4e m^2/s" % P["alpha"])
print("Temperature range on grid: %.1f - %.1f K" % (Tgrid.min(), Tgrid.max()))
print("Max boundary error: %.2e K" % bc_err)
print("PDE residual (FD check) median %.2e, max %.2e K/s  (T_t scale ~ %.1f)" %
      (np.median(res), res.max(), np.abs(Tt).mean()))
print("Files written to", OUT)
