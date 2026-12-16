# AeroTwin – Complete Data & Science Report (Dataset v0.2)

*Prepared by the Data & Science team member · December 16, 2026 · For the whole team: model, dashboard and project review*

## 1. Summary on one page

**Goal.** AeroTwin trains a Physics-Informed Neural Network (PINN) to predict how heat spreads inside a turbine blade from very few sensor readings. The Data & Science role provides the data and the physics definitions the PINN trains and is tested on.

**Why v0.2.** Version 0.1 used a rectangular box with walls held at a constant temperature. That was good for testing code, but not realistic. Version 0.2 fixes both problems:

|  | v0.1 | v0.2 |
| --- | --- | --- |
| Shape | Rectangular box | Curved airfoil blade (NACA 4420-like), extruded along the span |
| Surface condition | Fixed 300 K walls | Hot gas heating the surface (convection) |
| Gas temperature | None | Ramps up over 2 s; hotter in the middle of the span |
| Heat transfer strength | None | Strongest at the leading edge, weaker downstream |
| Root / tip | Same as other faces | Root cooled by air, tip exposed to hot gas |
| Ground truth | Exact formula | Finite-element simulation (about 25,000 mesh nodes) |

**Three things everyone must remember.**

1. **Inside the metal the physics is still the plain heat equation.** Only the surface condition is new.
2. **The surface condition is a separate loss term** with its own data file (`surface_points.csv`).
3. **`validation_nodes.csv` is the answer key.** Never train on it.

## 2. Quick recap: how a PINN learns

A PINN is a neural network that takes a position and a time (x, y, z, t) and outputs a temperature T. Instead of learning only from measurements, it is also punished whenever its output breaks a physics law. Because the law must hold at thousands of points inside the blade, the network has very little freedom to be wrong, even where nobody measured.

Training minimises one combined number, the loss:

**Loss = w₁·(heat equation error) + w₂·(surface/boundary error) + w₃·(initial-condition error) + w₄·(sensor error)**

Each term needs its own data file. That is why the dataset is a set of small tables instead of one big table.

## 3. The physics of v0.2

### 3.1 Inside the metal: conduction

At every point inside the solid blade, at every time:

**ρ · c\_p · ∂T/∂t = k · (∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)**

| Symbol | Meaning | Value used |
| --- | --- | --- |
| T | Temperature (K) | unknown, the network output |
| ρ | Density | 8190 kg/m³ |
| c\_p | Specific heat (energy needed to warm the metal) | 435 J/(kg·K) |
| k | Thermal conductivity (how easily heat flows) | 11.4 W/(m·K) |
| α = k/(ρ·c\_p) | Thermal diffusivity (how fast heat spreads) | 3.2 × 10⁻⁶ m²/s |

The material is an Inconel 718-like nickel alloy, typical for turbine blades. The curved shape does not change this equation. The shape only decides where the equation is applied (only inside the blade).

### 3.2 At the surface: convection from the hot gas (Robin boundary condition)

The boundary condition says what happens on the surface of the blade. In v0.1 the surface temperature was forced to a fixed number. In v0.2 the surface is heated by the passing gas:

**k · ∂T/∂n + h · (T − T\_gas) = 0**

- **n** is the outward normal: the direction pointing out of the metal, perpendicular to the surface.
- **∂T/∂n** is how quickly temperature changes as you step out through the surface.
- **h** is the convective heat-transfer coefficient (W/m²K): how strongly the gas heats the surface.
- **T\_gas** is the temperature of the gas touching that spot.

**In words:** the heat flowing from the gas into the surface (h times the temperature difference) must equal the heat conducted away inward (k times the temperature slope). If the gas is much hotter than the metal, a lot of heat enters. As the surface warms up, the heat flow falls. So the surface temperature is **part of the answer**, not an input.

**Everyday picture:** a metal spoon in a hot oven. The air heats the outside, and conduction then carries that heat into the spoon. How fast the middle warms depends on how strongly the air heats the surface (h) and how well the metal conducts (k).

This type of condition is called a Robin (or convective) boundary condition. The old fixed-temperature condition from v0.1 was a Dirichlet condition.

### 3.3 Initial condition

The whole blade starts at ambient temperature: **T = 300 K at t = 0, everywhere.**

### 3.4 The hot-gas model (given functions, not predicted)

The PINN does not simulate the gas flow. The gas enters through two known functions, both defined in `blade_physics.py` so the whole team uses identical numbers.

**Gas temperature.** T\_gas(z, t) = 300 + (T\_peak(z) − 300) × ramp(t)

- ramp(t) rises smoothly from 0 to 1 over the first 2 seconds (like an engine accelerating), then stays at 1.
- T\_peak(z) = 1100 + 300 · exp(−((z/span − 0.6)/0.25)²). The gas is hottest at about 60% of the span (1400 K) and cooler near the root and the tip (about 1100 K). This mimics the real radial temperature profile in a turbine.

**Heat-transfer coefficient.** h(x) = 1000 + 1500 · exp(−(x/chord)/0.10) W/(m²K) on the airfoil surface and the tip. It is largest at the leading edge, where the gas hits the blade head-on (about 2500), and falls to about 1000 further back.

**Root face (z = 0).** The blade root is attached to the disk and cooled. It sees 300 K air with a weaker coupling, h = 500.

**Surface IDs** used in the data files:

| surface\_id | Surface | Gas side |
| --- | --- | --- |
| 0 | Airfoil surface (the curved sides) | Hot gas |
| 1 | Root face, z = 0 | Cool air, 300 K |
| 2 | Tip face, z = span | Hot gas |

### 3.5 Is a full 3D model really needed? A quick check

The Biot number Bi = h·L/k compares surface heat transfer with internal conduction. With L = 5 mm (half the thickness), h = 1000 to 2500 and k = 11.4:

**Bi ≈ 0.4 to 1.1**

When Bi is about 1 or more, the inside of the metal is clearly cooler than the surface, so there are real temperature gradients and a full 3D model is justified. The conduction time scale L²/α ≈ 8 s also matches our 10-second window, so the interesting heating happens inside it.

### 3.6 The complete problem in one box

Find T(x, y, z, t) on the airfoil-shaped blade, for 0 ≤ t ≤ 10 s, such that:

1. **Inside:** ρ·c\_p·∂T/∂t = k·∇²T
2. **Surface:** k·∂T/∂n + h·(T − T\_gas) = 0
3. **Start:** T = 300 K at t = 0
4. **Sensors:** T matches the measured values at the sensor positions

## 4. How the ground truth was made

### 4.1 Why we need a simulation

In v0.1, a box with fixed walls had an exact solution (a sum of sine waves). A curved blade with convective heating has **no exact formula**. So the true temperatures come from a numerical solver, as they would from a real engineering tool. It plays the role of the CFD/thermal solver in the project description.

### 4.2 Steps

1. **Geometry.** A NACA 4420-like airfoil (4% camber, 20% maximum thickness) scaled to a 50 mm chord, so the thickest part is 10 mm. The trailing edge is cut at 97% of the chord and closed, so that no needle-sharp elements appear. The airfoil is extruded 100 mm along the span.
2. **Mesh.** The blade is filled with small tetrahedra (tools: gmsh). The fine mesh has **25,573 nodes and 124,620 tetrahedra**, with element size about 1.5 mm.
3. **Finite Element Method (FEM).** The heat equation and the convective boundary are converted into a large matrix system (tools: scikit-fem, linear tetrahedral elements): **C·dT/dt + A·T = b(t)**. C holds the heat storage, A holds conduction plus surface convection, and b(t) holds the gas heating.
4. **Time stepping.** Crank–Nicolson (second-order accurate), step 0.025 s, solution stored every 0.1 s (101 time frames).
5. **Sampling.** The training and test files are drawn from the mesh and the solution (see section 5).

### 4.3 Accuracy

I solved the same problem again on a coarser mesh (about 8,900 nodes) and compared it with the fine mesh:

| Time | Relative L2 difference | Mean difference | Largest local difference |
| --- | --- | --- | --- |
| 2 s | 1.7% | 4.4 K | 62.6 K |
| 5 s | 0.8% | 3.5 K | 44.1 K |
| 10 s | 0.4% | 2.8 K | 61.3 K |

This shows the solution is stable under mesh refinement. The coarse mesh is the one with the errors, mostly at the sharp edges, so the fine-mesh ground truth is expected to be accurate to roughly 1% overall. **Practical consequence:** a PINN error below about 1% on the validation file is not meaningful, because it is already inside the ground-truth uncertainty.

### 4.4 What the solution looks like

Temperatures at the end of the 10 s window range from about 541 K to 1280 K. The preview image `preview_cross_section.png` shows a cross-section at 60% span at 0.5, 2, 5 and 10 s. The thin leading and trailing edges heat up first, because they have little metal to warm and high h (leading edge). The thick middle stays cooler for longer. This is the expected physical behaviour and a useful visual check for the dashboard team.

## 5. The dataset files

The zip `aerotwin_dataset_v0.2.zip` contains `blade_physics.py`, `generate_dataset_v02.py`, and the folder `data/`.

| File | Rows | Columns | Role |
| --- | --- | --- | --- |
| `collocation_points.csv` | 30,000 | x, y, z, t | Points inside the blade where the heat equation is enforced. **No temperature.** |
| `surface_points.csv` | 9,000 | x, y, z, t, nx, ny, nz, h, T\_gas, surface\_id | Points on the surface where the convective condition is enforced. Includes the outward normal and the h and T\_gas values. **No temperature.** (8,453 airfoil, 265 root, 282 tip) |
| `initial_condition_points.csv` | about 5,000 | x, y, z, t, T | Points at t = 0 with T = 300 K |
| `sensor_data.csv` | 1,200 | sensor\_id, x, y, z, t, T\_measured, on\_surface | 60 virtual sensors (40 inside, 20 on the surface) × 20 readings, with 2 K Gaussian noise |
| `validation_nodes.csv` | about 281,000 | x, y, z, t, T\_true | **Answer key.** All mesh nodes at 11 times (every 1 s). **Testing only.** |
| `mesh_surface_viewer.json` | n/a | vertices, faces, times, T | Blade surface mesh and temperature frames every 0.5 s, for the 3D dashboard |
| `fem_solution_full.npz` | n/a | nodes, tets, times, T | Full solution: 101 frames on all nodes |
| `config.json` | n/a | n/a | All parameters, scaling factors and suggested settings |
| `preview_cross_section.png` | n/a | n/a | Picture of the temperature field |

`blade_physics.py` contains the functions every team should import instead of retyping: `h_coef`, `T_gas`, `T_gas_peak`, `ramp`, `inside_blade`, `airfoil_outline` and `bbox`. It also holds the material constants.

**Why no file has temperature at every point.** A PINN is meant to learn from very little labelled data. If we trained on a full table, it would be an ordinary network and the physics would add nothing. The full table exists only as the answer key.

## 6. How the model team uses the files

| Loss term | Data file | Formula |
| --- | --- | --- |
| Heat equation | `collocation_points.csv` | r = ρ·c\_p·∂T/∂t − k·(T\_xx + T\_yy + T\_zz); loss = mean(r²) |
| Convective surface | `surface_points.csv` | r\_bc = k·(∂T/∂n) + h·(T − T\_gas), with ∂T/∂n = nx·T\_x + ny·T\_y + nz·T\_z; loss = mean(r\_bc²) |
| Initial condition | `initial_condition_points.csv` | loss = mean((T − 300)²) |
| Sensors | `sensor_data.csv` | loss = mean((T − T\_measured)²) |

Sketch of the two physics terms (PyTorch, derivatives by autograd):

```
# inside the blade
T   = model(xyzt)
T_t = grad(T, t)
lap = grad(grad(T, x), x) + grad(grad(T, y), y) + grad(grad(T, z), z)
loss_pde = ((RHO*CP*T_t - K*lap)**2).mean()

# on the surface
T = model(xyzt_surface)
dT_dn = nx*grad(T, x) + ny*grad(T, y) + nz*grad(T, z)
loss_bc = ((K*dT_dn + h*(T - T_gas))**2).mean()
```

(`grad` means `torch.autograd.grad(..., create_graph=True)`. Libraries such as DeepXDE do the same thing internally.)

**Suggested starting settings** (also in `config.json`): 4 hidden layers × 128 neurons, tanh activation, Adam at 1e-3 and then L-BFGS, loss weights about PDE 1, surface 10, initial 10, data 10.

**Tip: debug on v0.1 first.** The v0.1 box dataset has an exact solution and is simpler. Get the PINN code working there, then switch to v0.2.

## 7. Scaling the variables (common source of bugs)

Raw numbers are very different in size: x about 0.05, t up to 10, T from 300 to 1400, α about 1e-6. Mixed sizes make training unstable, so scale:

- x, y, z to \[0, 1\] using the bounding box in `config.json`; t to \[0, 1\] by dividing by 10 s
- T\_nd = (T − 300) / 1000

**Warning:** after scaling, the coefficients in the equations change too (k, ρ·c\_p, h and the normal derivative). The easiest safe approach: let the network take scaled inputs internally, but compute derivatives with respect to the **physical** coordinates (keep the physical x, y, z, t as the tensors that autograd differentiates, and scale them inside the model’s forward function). Then the physics formulas stay exactly as written in section 3, and the scaling mistakes disappear.

## 8. How to score the model

Use `validation_nodes.csv` only for testing.

1. **Overall error:** relative L2 error = ‖T\_pred − T\_true‖ / ‖T\_true‖ over all validation rows. First target: below 5%. Better: below 2%. Below about 1% is already at the accuracy of the ground truth (section 4.3).
2. **Error by time:** report at t = 1, 2, 5 and 10 s. Early times are usually harder, because of the sharp heating front.
3. **Surface error:** compute the error only at surface nodes. The convective condition is the hardest part, so this number is the one to watch.
4. **Residual maps:** plot the heat-equation residual on a cross-section to show where the physics is violated.
5. **Physics audit (mid-project review):** show that the residual is small even at places far from every sensor. This is the proof that the PINN is using physics and not only memorising sensors.
6. **Compare with an ordinary network** trained only on the sensor data. The gap between the two is the headline result of the project.

## 9. The inverse problem (Week 3)

**Task:** recover the conductivity k from the sensor readings without being told its value. The true value is **k = 11.4 W/(m·K)**.

Make k a trainable parameter. A safe way is k = 11.4 × exp(θ) with θ trainable and starting near 0 (or start k from a wrong guess such as 8 or 15, to prove it really finds the answer). Note that k appears in both the interior equation and the surface condition, so use the same trainable k in both terms. Report the recovered k and its error in percent. Because the sensors contain 2 K of noise, recovery within a few percent is a good result.

## 10. What each teammate does

**Model / PINN engineer**

1. Read sections 3, 6, 7 and 8.
2. Debug the code on the v0.1 box data.
3. Load the four training files of v0.2 and build the four loss terms.
4. Tune the loss weights (the most frequent failure is one term dominating), add more collocation and surface points near the leading edge if the error stays high, and try Fourier features if the network cannot fit the sharp edges.
5. Report the metrics in section 8 on `validation_nodes.csv`.

**Dashboard / frontend engineer**

- Load `mesh_surface_viewer.json`: `vertices` are 3D positions in metres, `faces` are triangles (indices into `vertices`), `times` are the time stamps, and `T[i]` is the temperature of every vertex at `times[i]`.
- Colour the surface by temperature with a heatmap, and connect the time slider to the frames. Later, replace `T` with the PINN predictions at the same vertices.
- Note the blade is long and thin (50 × 10 × 100 mm), so scale the camera accordingly. The z axis is the span, root at 0.

**Data & Science (me)**

- Maintain `blade_physics.py` and the generator, and keep `config.json` current.
- Produce robustness versions (fewer sensors, more noise) and later versions with richer physics.
- Answer questions about the data and review results for physical sense.

**Project lead / review**

- The mid-project Physics Audit is covered by section 8 (points 3 to 5), and the inverse discovery by section 9.

## 11. Limitations (be honest in the review)

- **Simplified gas side.** The gas is represented by given functions h and T\_gas. It is a one-way coupling: the gas heats the blade, and nothing feeds back. There is no Navier–Stokes flow simulation.
- **Constant material properties.** Real k, ρ and c\_p change with temperature.
- **No thermal stress.** The project’s use case mentions thermal stress. This dataset gives only the temperature field, which is the input for a later stress calculation.
- **No cooling holes, coatings or radiation.**
- **Idealised blade.** A standard airfoil shape, no twist, and a blunted trailing edge.
- **Synthetic data.** Sensors are virtual: sensor positions are mesh nodes, and the noise is simple Gaussian.
- **Numerical ground truth.** Accurate to about 1% (section 4.3), not exact.

A good score on this dataset shows that the method and the code work. It does not by itself guarantee a match with a real engine.

## 12. Roadmap

| Version | Planned upgrade |
| --- | --- |
| v0.3 | Temperature-dependent conductivity k(T), and a simple cooling effect (film cooling or cooling holes) |
| Robustness study | How few sensors and how much noise the PINN tolerates (for example 10, 30 and 60 sensors; 0, 2 and 10 K noise) |
| Later | Thermal-stress field computed from the temperature; benchmark timings for the PINN against the solver (Week 4 chart); real CAD or CFD data if provided, in the same column format |

## 13. How to regenerate or change the data

Python 3 with the packages `numpy`, `scipy`, `matplotlib`, `gmsh` and `scikit-fem` is needed.

```
python generate_dataset_v02.py
```

The script builds the mesh, runs the solver, writes all files in `data/`, draws the preview and repeats the mesh-convergence check (about 40 seconds). The random seed is fixed (42), so everybody gets identical files. To change the problem, edit the numbers at the top of `blade_physics.py` (material, gas temperature, h, ramp time) or the sampling sizes in `generate_dataset_v02.py`, then run it again. Always tell the team the new version number when data changes.

## 14. Glossary

- **PINN:** a neural network trained with both data and a physics equation.
- **PDE:** partial differential equation, a law linking how a quantity changes in space and in time.
- **Collocation points:** points where the network is checked against the physics law.
- **Boundary condition:** what is forced to happen at the surface of the object.
- **Robin (convective) boundary condition:** heat entering the surface from the fluid equals heat conducted inward: k·∂T/∂n + h·(T − T\_gas) = 0.
- **Outward normal:** the direction perpendicular to the surface, pointing out of the metal.
- **h (convective coefficient):** how strongly the gas heats the surface.
- **Initial condition:** the state at t = 0.
- **Biot number:** surface heat transfer compared with internal conduction.
- **FEM:** finite element method, a numerical way of solving a PDE on a mesh.
- **Mesh / node / tetrahedron:** the blade divided into small cells; nodes are the corner points.
- **Relative L2 error:** overall percentage error between prediction and truth.
- **Inverse problem:** discovering an unknown physical value (here k) from measurements.
- **Residual:** how much a proposed solution breaks an equation (zero means it obeys it).
- **Autograd:** PyTorch’s automatic derivative calculation.
- **Validation set:** data kept aside only for testing.
