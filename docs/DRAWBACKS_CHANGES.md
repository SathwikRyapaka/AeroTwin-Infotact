# AeroTwin – Remaining Drawbacks and Planned Changes (after Dataset v0.2)

*Data & Science · December 18, 2026 · Audience: whole team and project review*

This document lists, honestly, **what is still wrong or too simple in dataset v0.2**, why each point matters, and **what we plan to change, in what order**. The changes are proposals from the Data & Science side. Items marked **decision needed** depend on the team or instructors (section 5).

---

## 1. Where we are

| Item | Status |
|---|---|
| v0.1 (box, fixed walls, exact solution) | Done; use it to debug PINN code |
| v0.2 (curved airfoil, convective hot gas, FEM ground truth) | Done; mesh-convergence difference 0.4% to 1.7% |
| Loss-function report for v0.2 | Done; formulas documented, code sketch **not yet run on a trained model** |
| PINN trained on v0.2 | **No results yet** that I have seen, so none of the drawbacks below have been tested against real training behaviour |

The last point matters: some drawbacks may turn out not to matter, and others may appear once the model team trains. First training results should re-order this list.

---

## 2. Remaining drawbacks

Severity: **High** = can mislead the project result; **Medium** = limits realism or usefulness; **Low** = polish.

### 2.1 Physics realism

| # | Drawback | Why it matters | Severity |
|---|---|---|---|
| P1 | **Constant material properties.** k, ρ, c_p do not change with temperature, but the metal goes from 300 K to about 1280 K | Real conductivity of nickel alloys changes substantially over this range (to be confirmed from a material data source). The PDE becomes nonlinear in reality, and our PINN would learn an easier problem | High |
| P2 | **Gas side is a given formula.** `h` depends only on chord position; the pressure and suction sides are treated alike; `T_gas` is an analytic profile | Real heat transfer has a stagnation peak, boundary-layer transition and side-to-side differences. The PINN never has to deal with this | Medium |
| P3 | **No cooling, no coating.** No internal cooling passages, film cooling or thermal barrier coating | Real blades rely on these; they change the temperature field strongly | Medium |
| P4 | **No radiation.** At about 1000 to 1400 K radiation is not negligible | Adds a nonlinear (T⁴) surface term | Low |
| P5 | **No thermal stress.** Only the temperature field exists. The project statement is about thermal stress on the blade | The stated use case is not yet covered by the data | High (for scope), see decision D2 |
| P6 | **One operating scenario.** One 10 s ramp-and-hold, one blade, one set of parameters | A PINN that fits one scenario proves little about generalisation; there are no cycles (accelerate, hold, decelerate) and no parameter variation | Medium |

### 2.2 Geometry

| # | Drawback | Why it matters | Severity |
|---|---|---|---|
| G1 | **Idealised blade.** Standard NACA 4420-like airfoil, no twist, no platform, fillets or shroud; trailing edge cut at 97% chord and closed | The sharp-curvature regions where real failures start are simplified | Medium |
| G2 | **Not the team's real CAD.** The project describes translating a 3D CAD model into a grid. Our pipeline builds the shape from a formula | Pipeline is reusable (gmsh can import STEP files) but untested with real CAD | Medium, see decision D1 |

### 2.3 Sensors

| # | Drawback | Why it matters | Severity |
|---|---|---|---|
| S1 | **Unrealistically easy sensors.** Random positions, Gaussian noise of 2 K, no bias, no drift, no dropout, no response-time lag | Real thermocouples are few, placed at engineering-sensible spots, and imperfect | Medium |
| S2 | **Sensors are mesh nodes.** Exact FEM values (plus noise) | Slightly optimistic; sensors should be allowed at arbitrary points | Low |
| S3 | **One sensor layout (60 sensors).** No study of how few sensors suffice | "Learns from very little data" is the project's main claim and is not yet measured | High |

### 2.4 Ground truth and verification

| # | Drawback | Why it matters | Severity |
|---|---|---|---|
| V1 | **Solver verified only by mesh convergence.** No comparison with an independent analytic benchmark | Convergence shows stability, not correctness. A flat-plate convection problem has a known solution and should be tested | High |
| V2 | **Accuracy about 1% overall, local errors up to about 60 K** at sharp edges (coarse-vs-fine comparison) | PINN errors below about 1% are meaningless; edge regions are the least trustworthy | Medium |
| V3 | **Validation only at mesh nodes and 11 time points** | Coarse sampling in time (every 1 s) while the fast heating happens in the first 2 s | Low |

### 2.5 Process and consistency

| # | Drawback | Why it matters | Severity |
|---|---|---|---|
| C1 | **`config.json` and the loss report disagree on scaling.** `config.json` scales each axis by its own bounding box; the loss report recommends one common length (0.01 m) for the physics | The team could implement the wrong scaling and get wrong normals and a wrong Laplacian | High (easy fix) |
| C2 | **No dataset integrity tests.** Checks ran once inside the generator, not as a reusable test | Any change to the data could silently break it | Medium |
| C3 | **No data dictionary or README for the dataset folder** | Teammates must read long reports to learn column meanings | Medium |
| C4 | **Large generated files in the repository** (`validation_nodes.csv` about 15 MB, the `.npz` and `.json` files) | The generator is reproducible in about 40 s; storing every version of big files bloats the repo | Low |
| C5 | **No version tagging or changelog** | Teammates cannot tell which data version a result came from | Medium |
| C6 | **Loss code sketch is untested** | Formulas and measured magnitudes are checked; the PyTorch code has not been run | Medium |

---

## 3. Planned changes

Sizes are relative effort: **S** small (hours), **M** medium (a day or two), **L** large (several days).

### Step A – v0.2.1: fix and harden (do first, mostly S)

| Change | Fixes | Size |
|---|---|---|
| Update `config.json` to the common-length scaling (L_c = 0.01 m, `Fo` and `Bi` values, weight meaning) | C1 | S |
| Add `datasets/Datasetv02/README.md` with a data dictionary (every file, column, unit, row count) | C3 | S |
| Add `check_dataset.py`: automatic tests (columns present, points inside the blade, unit normals, outward sign test, no NaN, IC all 300 K, row counts) | C2 | S |
| Verify the solver against an independent benchmark (flat slab with convection and a known series solution) and report the error | V1 | M |
| Add `.gitignore` for large generated files, and keep only the scripts plus small files; teammates regenerate with one command (or agree on Git LFS) | C4 | S |
| Add a `CHANGELOG.md` and tag data versions (`data-v0.2`, `data-v0.2.1`) | C5 | S |
| Run the loss sketch in a minimal PyTorch test (derivative check on a known function, overfit one batch) and fix any bug | C6 | M |

**Done when:** all checks pass with one command, the benchmark error is documented, and `config.json` agrees with the loss report.

### Step B – Sensor robustness study (M, high value for the project claim)

Generate sensor files for a grid of settings, from the same ground truth:

| Factor | Levels |
|---|---|
| Number of sensors | 5, 10, 30, 60 |
| Noise (σ) | 0 K, 2 K, 10 K |
| Placement | random, surface-only, engineering-style fixed layout |
| Imperfections | off, then bias/dropout/lag on |

Output: one file per setting plus a table of settings, so the model team can plot **error vs. number of sensors** and **error vs. noise**, and compare with an ordinary network trained on the same sensors. Fixes S1, S2, S3.

**Done when:** the files and the settings table exist and the model team has used at least one of them.

### Step C – v0.3: more realistic physics (M to L)

| Change | Fixes | Size |
|---|---|---|
| **Temperature-dependent properties** k(T), c_p(T). The PDE becomes ρ·c_p(T)·∂T/∂t = ∇·(k(T)·∇T). Needs a nonlinear (iterative) solver and a new PDE loss. The inverse problem then recovers the coefficients of k(T) | P1 | L |
| **Thermal barrier coating** as an effective surface resistance, h_eff = 1 / (1/h + t_c/k_c). Cheap and realistic | P3 | S |
| **Better gas-side model:** different h on pressure and suction sides, a stagnation peak and a transition region (from standard correlations, or from CFD data if available) | P2 | M |
| **Several scenarios:** vary peak gas temperature, ramp time and h; add a cycle (accelerate, hold, decelerate) over a longer window such as 60 s. Output one run per scenario | P6 | M |
| **Radiation** term at the surface (optional) | P4 | S |

**Done when:** the solver is re-verified (Step A benchmark extended), mesh convergence is re-run, and the loss report gains a v0.3 section describing the new terms.

### Step D – v0.4 and later: scope extension (L)

| Change | Fixes | Size |
|---|---|---|
| **Internal cooling passages** (geometry with holes along the span, extra Robin surface with coolant temperature) | P3 | L |
| **Real CAD import** through the same mesh pipeline, if the team or instructors provide a STEP file | G2, G1 | M |
| **Thermal stress:** solve thermoelasticity on the same mesh and provide displacement and von Mises stress as additional fields (and later as a coupled loss) | P5 | L |
| **Finer ground truth** near the edges (local mesh refinement or quadratic elements) and denser time frames early on | V2, V3 | M |
| **Benchmark timings** of the PINN against the solver for the Week 4 speed chart | project goal | M |

---

## 4. Recommended order

1. **Now:** Step A (it removes the C1 mismatch and the verification gap, and costs little).
2. **In parallel with the model team's first training:** Step B (answers the core "few sensors" claim).
3. **After first training results:** pick from Step C, based on what the PINN finds hard (for example, if the surface term is the bottleneck, do the gas-side model first).
4. **Only if time and scope allow:** Step D.

Reasoning: realism that nobody can yet train on is wasted effort. The first training results should decide how far to go in Step C.

---

## 5. Decisions needed from the team

| # | Question | Why it matters |
|---|---|---|
| D1 | Will the instructors or company provide **real CAD, CFD or sensor data**? | If yes, parts of Step C and D become "replace synthetic with real" and the schedule changes |
| D2 | Is **thermal stress** required in the final scope, or is the temperature field enough? | Decides whether Step D's thermal-stress work is needed |
| D3 | **Git policy for large data files**: regenerate on demand, Git LFS, or shared storage? | Affects the repo size and how teammates get data |
| D4 | What **accuracy target** counts as success at the review (for example, relative L2 below 5%)? | Sets when the PINN counts as done; note the ground truth is accurate only to about 1% |
| D5 | **GPU availability** for the Week 4 target of millions of collocation points | Decides how large the collocation sets must be |
| D6 | Align parameters (material, gas temperature, h) with the team's NASA EEE HPT research note in `docs/` | I have not reviewed that note, so v0.2 values may differ from it; someone should compare |

---

## 6. How we will know it is better

| Version | Acceptance check |
|---|---|
| v0.2.1 | `check_dataset.py` passes; solver within an agreed tolerance of the analytic benchmark; `config.json` and loss report consistent |
| Robustness study | Settings table and files delivered; error-vs-sensors curve produced by the model team |
| v0.3 | Re-verification and convergence repeated; changelog and loss report updated; PINN trained on at least one new scenario |
| v0.4+ | Defined case by case once D1 and D2 are answered |

---

## 7. Suggested commit

- **File:** `docs/DRAWBACKS_AND_PLANNED_CHANGES.md`
- **Message:** `docs: list remaining drawbacks of dataset v0.2 and planned changes (v0.2.1, sensor study, v0.3, v0.4)`
