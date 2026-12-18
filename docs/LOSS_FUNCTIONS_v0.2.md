# AeroTwin – Loss Functions for Dataset v0.2

*Data & Science · December 17, 2026 · Audience: model/PINN engineer, project review*

This report defines **exactly which loss terms the PINN is trained with on dataset v0.2, which data file feeds each term, how to scale them, and how to check that they work.** The physics behind them is in `AeroTwin – Complete Data & Science Report (v0.2)`. Everything here uses the files and functions in `aerotwin_dataset_v0.2.zip` (`blade_physics.py`, `data/*.csv`).

---

## 1. Overview

The network is a function `T = NN(x, y, z, t)`. Training minimises

**L = w_pde · L_pde + w_bc · L_bc + w_ic · L_ic + w_data · L_data**

| Term | What it enforces | Data file | Has temperature labels? |
|---|---|---|---|
| `L_pde` | Heat conduction inside the metal | `collocation_points.csv` (30,000 pts) | No |
| `L_bc` | Convective heating at the surface (Robin condition) | `surface_points.csv` (9,000 pts) | No |
| `L_ic` | Blade starts at 300 K | `initial_condition_points.csv` (≈5,000 pts) | Yes (all 300 K) |
| `L_data` | Match the sensors | `sensor_data.csv` (1,200 readings) | Yes (noisy) |
| *(test only)* | Score the model | `validation_nodes.csv` | **Never train on it** |

Compared with v0.1 the only structural change is `L_bc`: the old fixed-temperature wall term (`T − 300`) is replaced by a convective condition that needs the surface normal, `h` and `T_gas`. The files already contain all three.

---

## 2. The four terms in physical units

**Inside the metal (PDE residual)**

`r_pde = ρ·c_p·∂T/∂t − k·(∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)`, `L_pde = mean(r_pde²)`

**On the surface (Robin / convective residual)** – `n = (nx, ny, nz)` is the outward unit normal from `surface_points.csv`

`r_bc = k·(nx·∂T/∂x + ny·∂T/∂y + nz·∂T/∂z) + h·(T − T_gas)`, `L_bc = mean(r_bc²)`

**Initial condition:** `r_ic = T − 300` at t = 0, `L_ic = mean(r_ic²)`

**Sensors:** `r_data = T − T_measured`, `L_data = mean(r_data²)`

Constants (`k = 11.4`, `ρ = 8190`, `c_p = 435`) and the functions `h_coef`, `T_gas` are in `blade_physics.py`. The CSV already stores `h` and `T_gas` per surface point, so they need not be recomputed for training.

> **Use `mean`, not `sum`.** The files have different sizes (30,000 vs 1,200 points); summing would make the biggest file dominate.

---

## 3. Why the raw terms cannot be used directly (measured on v0.2)

I measured the typical size of each residual ingredient on the v0.2 ground truth:

| Quantity | Typical size (median / 95th percentile) |
|---|---|
| `ρ·c_p·∂T/∂t` (PDE term) | 1.6 × 10⁸ / 4.4 × 10⁸ W/m³ |
| `h·(T_gas − T)` (surface flux) | 5.6 × 10⁵ / 9.2 × 10⁵ W/m² |
| Temperature change from start | up to ≈ 980 K |
| Sensor noise | 2 K |

Squared, these differ by **about 5 orders of magnitude** (≈10¹⁶ for the PDE vs ≈10¹¹ for the surface vs ≈10⁵ for temperature). Training on raw units means the PDE term swamps everything else, and the network ignores the boundary and the sensors. Dimensionless variables fix this.

---

## 4. Recommended scaling (nondimensional form)

Use **one common length for all three space coordinates**:

| Variable | Definition |
|---|---|
| `x*, y*, z*` | `x/L_c`, `y/L_c`, `z/L_c` with **L_c = 0.01 m** (the blade's maximum thickness) |
| `t*` | `t / 10 s` |
| `T*` | `(T − 300) / 1000` |

**Why a single L_c?** Scaling each axis by its own bounding box (as `config.json` suggests for the network inputs) makes the Laplacian anisotropic and the surface normal wrong. With one common scale, the normal vector `n` from the CSV stays a valid unit normal, and the equations keep a simple form.

The equations become:

**PDE:** `∂T*/∂t* = Fo · (∂²T*/∂x*² + ∂²T*/∂y*² + ∂²T*/∂z*²)`, with **Fo = α·t_end / L_c² = 0.32**

**Surface:** `∂T*/∂n* + Bi · (T* − T*_gas) = 0`, with **Bi = h·L_c / k**, where `T*_gas = (T_gas − 300)/1000`

Values: **Fo = 0.32**. **Bi ≈ 0.88 to 2.19** on the airfoil and tip (h from 1000 at the rear to 2500 at the leading edge), **0.44** on the root (h = 500).

Check on magnitudes (measured): `|∂T*/∂t*|` has median 0.46 and 95th percentile 1.2; the normal derivative `∂T*/∂n*` is about 0.49 (median). So **all residuals are now of order one**, and the weights can start near 1.

In these coordinates the domain is x* ∈ [0, 4.85], y* ∈ [−0.33, 0.69], z* ∈ [0, 10], t* ∈ [0, 1]. Put the mapping to the network's own input range (for example [−1, 1]) **inside** the model's forward function, and differentiate with respect to `x*, y*, z*, t*` – then the formulas above stay exactly as written.

---

## 5. Reference implementation (PyTorch sketch)

> **Status:** written to document the formulas; it has **not** been run on a trained model. Treat it as a starting point and test it (section 8).

```python
import torch

K, RHO, CP = 11.4, 8190.0, 435.0
ALPHA = K / (RHO * CP)
LC, T_END, T0, DT = 0.01, 10.0, 300.0, 1000.0
FO = ALPHA * T_END / LC**2            # 0.32

def d(f, x):                          # derivative by autograd
    return torch.autograd.grad(f, x, torch.ones_like(f), create_graph=True)[0]

# model(xs, ts) takes nondimensional x*,y*,z*,t* and returns T* = (T-300)/1000

def pde_loss(model, xs, ts):          # collocation_points.csv  (xs = xyz/LC, ts = t/T_END)
    xs.requires_grad_(True); ts.requires_grad_(True)
    Ts = model(xs, ts)
    T_t = d(Ts, ts)
    g = d(Ts, xs)                                             # (N,3)
    lap = sum(d(g[:, i:i+1], xs)[:, i:i+1] for i in range(3))
    return ((T_t - FO * lap) ** 2).mean()

def bc_loss(model, xs, ts, n, h, Tg):  # surface_points.csv (n, h, T_gas as stored)
    xs.requires_grad_(True)
    Ts = model(xs, ts)
    dT_dn = (d(Ts, xs) * n).sum(1, keepdim=True)
    bi = h * LC / K
    Tg_s = (Tg - T0) / DT
    return ((dT_dn + bi * (Ts - Tg_s)) ** 2).mean()

def ic_loss(model, xs):                # initial_condition_points.csv
    return (model(xs, torch.zeros_like(xs[:, :1])) ** 2).mean()     # T* = 0

def data_loss(model, xs, ts, T_meas):  # sensor_data.csv
    return ((model(xs, ts) - (T_meas - T0) / DT) ** 2).mean()

def total(model, batches, w):
    return (w['pde'] * pde_loss(model, *batches['pde'])
          + w['bc']  * bc_loss(model, *batches['bc'])
          + w['ic']  * ic_loss(model, *batches['ic'])
          + w['data']* data_loss(model, *batches['data']))
```

Before feeding the CSVs: divide `x, y, z` by `LC` and `t` by `T_END`. The normal `(nx, ny, nz)`, `h` and `T_gas` are used as stored (the normal is unchanged by a uniform scaling).

---

## 6. Weights and training schedule

**Starting weights** (as in `config.json`): `w_pde = 1`, `w_bc = 10`, `w_ic = 10`, `w_data = 10`. They are only a starting point for the nondimensional residuals above.

**Recommended routine**

1. Log the four terms **separately** every few hundred steps. A single total number hides failures.
2. If one term stays far above the others, raise its weight (or use an adaptive scheme that balances gradient norms).
3. Train with Adam (about 1e-3, decaying), then fine-tune with L-BFGS on a **fixed** set of collocation points (L-BFGS does not work well when the points change every step).
4. Resample or add collocation points where the residual is largest, especially near the **leading edge** (highest `h`) and the **thin trailing edge**.
5. Optional: apply the initial condition **exactly** by defining `T* = t* · NN(x*, t*)`. Then `T* = 0` at `t* = 0` automatically and `L_ic` can be dropped.
6. Optional: the gas ramps up in the first 2 seconds (`t* ≤ 0.2`), so the fast dynamics are early. Sample more collocation points at small `t`, or train on a growing time window.

**Sensor weighting note.** Noise of 2 K is only 0.002 in `T*`, so `L_data` at its best is about 4 × 10⁻⁶. That is correct and not a bug. It is why `w_data` is usually larger than the others once the physics terms have settled.

---

## 7. Inverse problem (Week 3): the loss when k is unknown

Make `k` trainable, for example `k = 11.4 · exp(θ)` with `θ` starting at 0 (or start from a deliberately wrong guess such as 8 or 15). In the nondimensional equations, **k enters twice**:

- `Fo = k · t_end / (ρ·c_p·L_c²)` in the PDE term
- `Bi = h·L_c / k` in the surface term

Use the **same** `k` in both. Because the sensors are the only term that fixes the absolute level, keep `L_data` active and give it a higher weight. True value: **k = 11.4 W/(m·K)**. With 2 K noise, recovery within a few percent is a good result.

---

## 8. Sanity tests to run before trusting any training result

| Test | Expected result |
|---|---|
| **Normal direction.** At the airfoil surface, early (t ≈ 1–3 s) | `∂T/∂n > 0` (the gas is hotter than the metal). In the data, `T_gas > T` held at 100% of the checked airfoil surface points. If the sign is negative, the normals or the BC sign are wrong |
| **Root face, late (t > 5 s)** | `∂T/∂n < 0` (the metal is hotter than the 300 K air). Held at 100% of the checked points |
| **Overfit one batch** | Each term can be driven near zero on a small fixed batch. If not, there is a bug in that term |
| **Scaling** | At initialisation all residuals are of order 1 (not 10⁸). If `L_pde` is huge, the units are wrong |
| **Derivative check** | Compare autograd `∂T/∂t` and the Laplacian with finite differences for a simple function such as `T* = sin(x*)·t*` |
| **Debug on v0.1 first** | The box dataset has an exact solution; get the loss code working there |

---

## 9. Evaluation (against `validation_nodes.csv`)

- **Relative L2 error** `‖T_pred − T_true‖ / ‖T_true‖` over all rows. First target below 5%, then 2%. The ground truth itself is accurate to roughly 1% (mesh-convergence check: 0.4%–1.7%), so going below ~1% is not meaningful.
- Report the error **by time** (1, 2, 5, 10 s) and **at surface nodes only**. The convective boundary is the hardest part.
- Plot the PDE residual map on a cross-section for the Physics Audit, and show it is small far from every sensor.
- Compare with an ordinary network trained only on `sensor_data.csv`. The gap is the project's headline result.

---

## 10. Typical failure modes

| Symptom | Likely cause | Fix |
|---|---|---|
| Output stays near 0 or near 300 K everywhere | PDE term dominates, or `L_data` too weak | Raise `w_bc`, `w_ic`, `w_data`; check scaling |
| Interior looks right, surface temperature wrong | `L_bc` too weak or normals misused | Raise `w_bc`; check the normal sign test; add surface points near the leading edge |
| Good at late times, bad at early times | Fast ramp not resolved | More points at small t; time-window training |
| Smooth blur at thin edges | Network too smooth | Fourier features or sine activations; denser collocation there |
| Loss small but validation error large | Over-fit to sensors, or residual points too few | More/resampled collocation points; check validation by region |
| k does not converge in the inverse run | k used in only one term, or `w_data` too low | Use the same k in both terms; raise `w_data` |

---

## 11. Limits of this setup

- The gas side is given by known functions (`h`, `T_gas`); the PINN does not predict the flow.
- Material properties are constant; no thermal stress, cooling holes or radiation in v0.2.
- The sensors are virtual (mesh nodes with Gaussian noise).
- The ground truth is a numerical solution (≈1% accuracy).

---

## 12. Suggested commit

- **File:** `docs/LOSS_FUNCTIONS_v0.2.md`
- **Message:** `docs: add loss-function report for dataset v0.2 (PDE, convective BC, IC, sensors; scaling, weights, tests)`
