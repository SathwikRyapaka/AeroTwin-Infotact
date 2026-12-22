# AeroTwin – Datasets v0.1 to v0.3 and Loss Functions (Team Guide)

Data & Science report for the whole team. Written for people who have not seen the data before.

## 1. The goal in one paragraph

We want a neural network that predicts the temperature inside a turbine blade at any point (x, y, z) and any time t, using very few sensor readings. A normal network would need thousands of measurements. A Physics-Informed Neural Network (PINN) also gets the heat-conduction law as part of its training, so the law fills the gaps between sensors.

Real blade data does not exist yet, so the data team generated synthetic datasets in three steps, each more realistic than the last.

| Version | Blade shape | Surface condition | Material | Ground truth |
| --- | --- | --- | --- | --- |
| v0.1 | Rectangular slab 50×10×100 mm | All faces fixed at 300 K | Constant properties | Exact formula (sine series) |
| v0.2 | Curved airfoil (NACA 4420-like), 50 mm chord, 100 mm span | Hot gas heats the surface (convection) | Constant properties | Finite-element solver |
| v0.3 | Same as v0.2 | Same as v0.2 | Conductivity and heat capacity change with temperature | Finite-element solver (nonlinear) |

**Use v0.3 for current work.** v0.1 and v0.2 are kept for testing code (v0.1 is the easiest case and has an exact answer).

## 2. The physics

### 2.1 Heat conduction inside the metal

Heat flows from hot to cold. At any point inside the solid:

- v0.1 and v0.2: ρ·cp·∂T/∂t = k·(T\_xx + T\_yy + T\_zz)
- v0.3: ρ·cp(T)·∂T/∂t = k(T)·(T\_xx + T\_yy + T\_zz) + K1·(T\_x² + T\_y² + T\_z²)

Symbols: T temperature (K), t time (s), ρ density (8190 kg/m³), cp heat capacity (J/kg·K), k conductivity (W/m·K). T\_xx means the second derivative of T along x (how curved the temperature profile is).

In words: the temperature at a point rises when its surroundings are hotter (positive curvature) and falls when they are colder.

### 2.2 Why v0.3 has an extra term

When k depends on T, the correct form of the law is ∂/∂x(k ∂T/∂x) + ∂/∂y(k ∂T/∂y) + ∂/∂z(k ∂T/∂z). With k = K0 + K1·(T − 300), the product rule gives k·(T\_xx+T\_yy+T\_zz) + K1·|∇T|². **If a teammate forgets the K1·|∇T|² term, the network learns slightly wrong physics.** The size of this term is about 0.45 against 0.32 for the main term in nondimensional units (section 4.5), so it is not small.

The material model used in v0.3 (Inconel 718-like, approximate linear fits):

- k(T) = 11.4 + 0.016·(T − 300) W/m·K
- cp(T) = 435 + 0.20·(T − 300) J/kg·K
- ρ = 8190 kg/m³ (constant)

These numbers are approximations written by the data team, not copied from a datasheet. They should be checked against a supplier datasheet before being quoted in any final report.

### 2.3 Boundary condition (what happens at the surface)

A boundary condition says what the surface does. There are two kinds in our data.

**Fixed temperature (v0.1).** Every face is held at 300 K, like a hot plate whose edges touch ice water. T = 300 at the surface.

**Convection / Robin condition (v0.2, v0.3).** Hot gas flows over the blade. Heat enters the metal at a rate proportional to the temperature difference between gas and surface:

k(T)·∂T/∂n + h·(T − T\_gas) = 0

- n is the unit normal pointing **out** of the metal.
- ∂T/∂n is how fast T changes as you step outward through the surface.
- h is the convective coefficient (W/m²K): how strongly the gas heats the surface. It is about 1000 to 2500, strongest at the leading edge, and 500 at the root.
- T\_gas is the gas temperature: it ramps from 300 K up to 1100 to 1400 K over 2 s, and is hottest around 60% of the span.
- The root (z = 0) sees 300 K air, so it acts as a cooled end. The tip (z = 100 mm) sees hot gas.

The surface temperature is **not given**. It is part of the answer, which is why this is a more realistic and harder problem than v0.1.

### 2.4 Initial condition

At t = 0 the whole blade is at 300 K.

### 2.5 Why these conditions give a unique answer

The heat law alone has infinitely many solutions. Adding the starting temperature and the surface condition leaves exactly one. The PINN finds it by making all of them true together. Sensors add extra confirmation and are essential for the inverse problem (section 6).

## 3. The dataset files

### 3.1 Files used for training

| File | Columns | What it teaches the network | Has a temperature label? |
| --- | --- | --- | --- |
| collocation\_points.csv | x, y, z, t | Points where the heat law must hold. 30,000 quasi-random points inside the blade (v0.2/v0.3). | No. The law supplies the check. |
| surface\_points.csv | x, y, z, t, nx, ny, nz, h, T\_gas, surface\_id | Points on the blade surface for the convection condition. 9,000 rows. Normal vector, h and T\_gas are included so nobody recomputes them. surface\_id: 0 = side surface, 1 = root, 2 = tip. | No. |
| initial\_condition\_points.csv | x, y, z, t, T | Starting state. 5,000 points at t = 0, all T = 300 K. | Yes |
| sensors\_NN\_noiseMMK.csv (v0.3) | sensor\_id, x, y, z, t, T\_measured, on\_surface | The only real-measurement-like data. Noisy readings at sensor locations over time. NN = number of sensors (05, 10, 30, 60), MM = noise in kelvin (00, 02, 10). Each sensor has 20 readings. Smaller sensor sets are subsets of larger ones. on\_surface = 1 for surface thermocouples. | Yes |

The recommended starting point is **sensors\_30\_noise02K.csv**. The 5 and 10 sensor files test how little data is enough, and the 10 K files test robustness to bad sensors.

v0.1 used different file names (boundary\_points.csv, sensor\_data.csv, validation\_grid.csv) with the same idea.

### 3.2 Files used only for testing and display

| File | Use |
| --- | --- |
| validation\_nodes.csv | The answer key: x, y, z, t and T\_true at every mesh node for 11 times. **Never train on it.** Use it to compute the error. |
| mesh\_surface\_viewer.json | Blade surface mesh and temperature frames for the Three.js dashboard. |
| config.json | Parameters, scaling advice and accuracy checks. |
| fem\_solution\_full.npz (v0.2) | Full solver output. |

### 3.3 Code files

| File | Purpose |
| --- | --- |
| generate\_dataset\_v03.py | Regenerates everything. Teammates normally do not need to run it. |
| blade\_physics.py | Shared formulas: blade shape, gas temperature, h. **Import this instead of retyping formulas.** |
| material.py | k(T) and cp(T). Import it too. |
| mesh\_utils.py | Mesh generation and surface normals. |

### 3.4 How the answer key was computed

For the curved blade there is no exact formula, so the answer key comes from a Finite Element Method solver. It divides the blade into about 25,500 nodes and about 125,000 small tetrahedra and steps forward in time (Crank-Nicolson, 0.025 s steps). Because k and cp depend on T in v0.3, the solver updates them at every step.

Accuracy checks run on v0.3:

- Energy balance: heat stored in the blade matches heat entering through the surface (relative error about 1e-10).
- Mesh check: a coarser mesh differs by 0.3% to 1.4% (relative L2) at 10 s and 2 s.
- Time-step check: halving the step count changes the result by about 2e-5.
- Regression check: with k and cp held constant the v0.3 solver reproduces the published v0.2 result within 0.7% at 2 s and 0.15% at 10 s.

Treat the answer key as accurate to about 1%, not exact.

## 4. The loss function

### 4.1 The idea

Training means adjusting the network weights to make a number called the **loss** small. The loss measures how wrong the network is. For a PINN, “wrong” means breaking any of the rules we know:

Loss = w\_pde·L\_pde + w\_bc·L\_bc + w\_ic·L\_ic + w\_data·L\_data

Each part uses its own data file. All four must be small at the same time.

| Term | Meaning | Data file | Needs temperature labels? |
| --- | --- | --- | --- |
| L\_pde | Network obeys the heat law inside the blade | collocation\_points.csv | No |
| L\_bc | Network obeys the convection condition at the surface | surface\_points.csv | No |
| L\_ic | Network starts at 300 K | initial\_condition\_points.csv | Yes (all 300) |
| L\_data | Network matches the sensors | sensors\_\*.csv | Yes |

### 4.2 How the network gets derivatives

The network is a smooth function T\_θ(x, y, z, t). With PyTorch automatic differentiation (autograd) we get ∂T/∂t, ∂T/∂x and the second derivatives exactly, with no mesh. This is why a neural network is used here. The network must use a smooth activation such as tanh, because ReLU has zero second derivative.

### 4.3 The four terms in detail (v0.3, SI units)

**Heat law residual** at every collocation point:

r\_pde = ρ·cp(T)·T\_t − \[ k(T)·(T\_xx + T\_yy + T\_zz) + K1·(T\_x² + T\_y² + T\_z²) \] L\_pde = mean(r\_pde²)

If the network’s output obeys physics at a point, r\_pde = 0.

**Convection residual** at every surface point:

r\_bc = k(T)·(T\_x·nx + T\_y·ny + T\_z·nz) + h·(T − T\_gas)\
L\_bc = mean(r\_bc²)

The bracket T\_x·nx + T\_y·ny + T\_z·nz is the derivative of T along the outward normal.

**Initial condition:** L\_ic = mean((T − 300)²) at t = 0.

**Sensors:** L\_data = mean((T − T\_measured)²).

### 4.4 Reference code

This is a sketch. It has **not** been run on a trained model, so the model teammate should test it first (section 7).

```python
import torch
from material import K0, K1, CP0, CP1, RHO

def d(f, x):
    return torch.autograd.grad(f, x, torch.ones_like(f), create_graph=True)[0]

def pde_residual(model, xyzt):            # xyzt: (N,4) tensor, requires_grad=True
    T = model(xyzt)
    g = d(T, xyzt)                         # columns: Tx, Ty, Tz, Tt
    Tx, Ty, Tz, Tt = g[:,0:1], g[:,1:2], g[:,2:3], g[:,3:4]
    Txx = d(Tx, xyzt)[:,0:1]
    Tyy = d(Ty, xyzt)[:,1:2]
    Tzz = d(Tz, xyzt)[:,2:3]
    k  = K0 + K1*(T - 300.0)
    cp = CP0 + CP1*(T - 300.0)
    return RHO*cp*Tt - (k*(Txx+Tyy+Tzz) + K1*(Tx**2+Ty**2+Tz**2))

def bc_residual(model, xyzt, n, h, Tgas):
    T = model(xyzt)
    g = d(T, xyzt)
    dTdn = g[:,0:1]*n[:,0:1] + g[:,1:2]*n[:,1:2] + g[:,2:3]*n[:,2:3]
    k = K0 + K1*(T - 300.0)
    return k*dTdn + h*(T - Tgas)
```

The code above works in SI units for clarity. **For real training, use the nondimensional form in section 4.5.**

### 4.5 Scaling (important)

In SI units the heat-law residual is roughly 10⁵ times larger than the surface residual, so it would swamp the other terms. The fix is to rescale everything to order 1. The recommended choice is **one common length for all axes**:

- x\* = x / L, y\* = y / L, z\* = z / L, with L = 0.01 m
- t\* = t / 10 s
- T\* = (T − 300) / 1000

Do not scale each axis by its own bounding box for the physics. That distorts the derivatives. If a network input needs a \[0, 1\] range, apply a separate linear map for the network input only.

The heat law in these variables (cp0 = 435, τ = 10 s, ΔT = 1000 K):

(cp/cp0)·T\*\_t = a·(k/k0)·∇*²T* + b·|∇*T*|²

with a = τ·k0/(ρ·cp0·L²) = 0.32 and b = τ·K1·ΔT/(ρ·cp0·L²) = 0.45 (approximately, from the v0.3 constants). The rescaling must use the same factors everywhere. If the PDE and the boundary condition use different scaling, training fails silently.

### 4.6 Weights

Starting values are w\_pde = 1, w\_bc = 10, w\_ic = 10, w\_data = 10. These are starting points, not tuned values. If the loss on one term stays large while the others are small, increase that term’s weight.

### 4.7 Why it fills in unmeasured points

A network trained only on 600 sensor readings could draw anything between them. The heat law holds at 30,000 points, the surface rule at 9,000, and the starting state at 5,000, so a smooth network has almost no freedom left except the true solution. That is the whole point of a PINN.

## 5. What the team should do

| Role | Task |
| --- | --- |
| Model team | Implement the four losses in nondimensional form. Train on collocation, surface, initial and one sensor file. Report the relative L2 error against validation\_nodes.csv. |
| Data/science | Support the model team; run the sensor-count and noise studies; improve the dataset (section 8). |
| Frontend team | Use mesh\_surface\_viewer.json for the 3D heatmap. Temperature frames are in kelvin. |

Evaluation: relative L2 error = ‖T\_pred − T\_true‖ / ‖T\_true‖ over validation\_nodes.csv. A first target is below 5%, then 1 to 2%.

## 6. Inverse problem

If a material property is unknown, make it a trainable parameter. In v0.3 the trainable values are **K0** (true 11.4) and **K1** (true 0.016). The network can only keep the heat-law residual small if these values are right, so training discovers them from the sensor readings. Check how close they get and how this changes with sensor count and noise.

## 7. First sanity tests before trusting any result

1. Evaluate the residual functions on the **true** solution (from validation\_nodes.csv, differentiated numerically) and confirm the residuals are small. This proves the formulas and the scaling are correct.
2. Check that the surface normals point out of the blade: on the heated surface, ∂T/∂n is positive, and at the cooled root it is negative.
3. Overfit a tiny set first, to check that the code runs.
4. Watch each loss term separately, not only the total.

Common failures: PDE term dominates and the network outputs a flat field; inconsistent scaling; forgetting the K1 term; training on validation\_nodes.csv by mistake.

## 8. Known limits (honest list)

- Synthetic data. No real turbine data has been used.
- The k(T) and cp(T) lines are approximations to be verified.
- Inconel 718 is normally not used much above about 970 K, and this dataset reaches about 1176 K. Treat the material as a demonstration material.
- No thermal barrier coating, cooling passages, radiation or thermal stress yet.
- The gas side is given as known functions h and T\_gas. The flow itself is not simulated.
- The sample sensor values are exact solver values plus Gaussian noise, which is easier than real sensor behaviour.
- The loss code has not been tested on a trained network.

Planned next: first PINN training results, then thermal barrier coating, cooling effects, multiple operating scenarios and thermal stress.

## 9. Glossary

- **PINN:** neural network trained with a physics law as part of its loss.
- **Collocation point:** point where the physics residual is checked.
- **Residual:** how far the network is from satisfying an equation (zero means perfect).
- **Boundary condition:** rule at the surface.
- **Robin condition:** surface rule linking heat flow to temperature difference with the gas.
- **Initial condition:** state at t = 0.
- **Normal vector:** unit arrow pointing out of the surface.
- **FEM:** finite element method, a numerical solver that splits the object into small elements.
- **Relative L2 error:** overall percentage error between prediction and truth.
- **Inverse problem:** finding an unknown parameter (here K0 and K1) from measurements.
