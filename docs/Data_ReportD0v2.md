# AeroTwin – Data & Science Report (Dataset v0.1)

*Prepared by the Data & Science team member · December 15, 2026 · Read this first, then open the dataset files.*

## 1. Why this document exists

Our project (AeroTwin) trains a Physics-Informed Neural Network (PINN) to predict how heat spreads inside a turbine blade. A neural network cannot train without data, so the Data & Science role prepares that data. This report explains, in simple words:

- what the data is and why it looks the way it does
- what every file means and who should use it
- what the generator script does
- what each teammate should do next

No physics background is needed to follow it.

## 2. The big idea in plain words

Imagine a student who has to predict the temperature everywhere inside a metal blade, but is only allowed to look at **a handful of thermometer readings**. A normal neural network would just draw a smooth curve through those few readings and guess wildly everywhere else.

A **PINN** gives the student two things instead of one:

1. **A few measurements** (the sensor readings).
2. **A rulebook** (the physics law of how heat moves).

While learning, the network is told off every time its answer breaks the rulebook. Because the rulebook has to hold at every point inside the blade, the network ends up with very little room to be wrong, even in places nobody measured.

So our dataset is not one big table. It is **a set of small tables, each one feeding a different part of the training**.

## 3. The physics: the heat equation

Heat spreads from hot regions to cold regions. The law that describes this is the **heat equation**:

**∂T/∂t = α · (∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)**

| Symbol | Meaning |
| --- | --- |
| T | Temperature (in kelvin, K) at a point |
| x, y, z | Position inside the blade (metres) |
| t | Time (seconds) |
| ∂T/∂t | How fast the temperature at that point is changing |
| ∂²T/∂x² etc. | How "curved" the temperature is around the point (a hot spot surrounded by cool metal is very curved) |
| α (alpha) | Thermal diffusivity: how fast this material spreads heat |

**In one sentence:** a point that is hotter than its surroundings cools down, and how fast it cools depends on how sharply it stands out and on the material (α).

α is calculated from three material properties:

**α = k / (ρ · c\_p)**

- k = thermal conductivity (how easily heat flows through the metal)
- ρ = density
- c\_p = specific heat (how much energy it takes to warm the metal up)

For our material (Inconel 718, a nickel alloy used in turbines), α ≈ 3.2 × 10⁻⁶ m²/s.

## 4. The four "conditions" the network must satisfy

The heat equation alone has many possible solutions. To get exactly one, we must also say **how the problem starts** and **what happens at the edges**. A PINN checks four things, and each one needs its own data.

### 4.1 The physics law (PDE) – collocation points

The network must obey the heat equation **everywhere inside the blade and during the whole 10 seconds**. We cannot check every point, so we pick 20,000 random points and check the law at each. These are called **collocation points**. They have **no temperature column**, because the check only needs the network's own output.

### 4.2 The boundary condition – the edges of the blade

A **boundary condition** says what is happening on the surface of the object, for the whole time.

**Everyday example:** put a hot metal plate into a bucket of ice water, holding all its edges in the water. The edges are forced to stay at the water temperature no matter what happens inside. The inside slowly cools towards it.

**In our dataset:** all 6 faces of the blade are held at **300 K** (about 27 °C), like a cooled surface. The file `boundary_points.csv` lists points on those faces at different times, each labelled T = 300. The network is penalised if it predicts anything else there.

This type (a fixed temperature value on the surface) is called a **Dirichlet** boundary condition. A later version will use a more realistic hot-gas boundary.

### 4.3 The initial condition – the starting picture

The **initial condition** says what the temperature looks like at time **t = 0**, before anything has started to change. In our data the blade starts with a hot interior (up to about 1027 K) and cooler towards the surface. `initial_condition_points.csv` lists points at t = 0 with their true starting temperature.

Without this, the network has no idea what story it is supposed to be continuing.

### 4.4 The sensor measurements – real-world anchors

`sensor_data.csv` imitates thermometers placed inside the blade: 40 sensors, each reading 10 times, with a little random noise (±2 K) added because real sensors are never perfect. This is the small "real data" part the project description talks about. It is also what lets us do the Week 3 **inverse problem** (see section 8).

## 5. How the network learns from these four things

Training minimises one combined number called the **loss**. A small loss means the network behaves well on all four conditions.

**Loss = w1 × (physics error) + w2 × (boundary error) + w3 × (initial-condition error) + w4 × (sensor error)**

- *Physics error:* at each collocation point, compute r = ∂T/∂t − α(T\_xx + T\_yy + T\_zz) from the network's output. If the network obeys the law, r = 0. The loss is the average of r².
- *Boundary error:* the average of (network temperature − 300)² on the boundary points.
- *Initial error:* the average of (network temperature − true starting temperature)² at t = 0.
- *Sensor error:* the average of (network temperature − sensor reading)² at the sensor positions.
- *w1 … w4* are weights that balance the four parts. Balancing them is one of the main tuning jobs.

The derivatives (∂T/∂t and the others) are computed automatically by PyTorch's **autograd** – no manual calculus and no mesh needed.

## 6. Our test problem (the numbers we chose)

| Item | Value | Why |
| --- | --- | --- |
| Material | Inconel 718 (approx.) | Typical turbine-blade alloy |
| Conductivity k | 11.4 W/(m·K) | Real-world value; the "hidden answer" in the inverse problem |
| Density ρ | 8190 kg/m³ | Real-world value |
| Specific heat c\_p | 435 J/(kg·K) | Real-world value |
| Diffusivity α | 3.2 × 10⁻⁶ m²/s | Calculated from the three above |
| Chord length (x) | 0.05 m | Simplified blade slab |
| Thickness (y) | 0.01 m | Thin enough for heat to cross it in 10 s |
| Span (z) | 0.10 m | Simplified blade slab |
| Time window | 0 to 10 s | Matches the 10-second slider in the dashboard |
| Wall temperature | 300 K | Boundary condition |
| Sensor noise | 2 K | Imitates real sensors |

A useful sanity check: heat spreads roughly √(α·t) ≈ 5.7 mm in 10 s, which is about the blade thickness. So the interesting behaviour happens inside our time window.

## 7. Why we used an exact formula to make the data

We do not yet have real blade data, CAD files or CFD results. Instead of waiting, the dataset is **computed from an exact mathematical solution** of the heat equation. For a box with fixed-temperature walls, the solution is a sum of sine-wave patterns, each fading over time at its own rate:

**T(x,y,z,t) = 300 + Σ A · sin(lπx/Lx) · sin(mπy/Ly) · sin(nπz/Lz) · e^(−α·π²·(l²/Lx² + m²/Ly² + n²/Lz²)·t)**

Benefits:

- We know the **true temperature at any point**, so we can score the PINN exactly.
- The Week 3 inverse task has a known right answer (true α = 3.2 × 10⁻⁶).
- The data is guaranteed to obey the physics (we verified this, see section 10).

Limitation: it is a simplified blade (a rectangular box, conduction only). Section 12 lists how it will become more realistic.

## 8. The files, one by one

All files are in the zip `aerotwin_base_dataset_v0.1.zip`.

| File | Rows | Columns | Purpose | Who uses it |
| --- | --- | --- | --- | --- |
| `collocation_points.csv` | 20,000 | x, y, z, t | Points where the physics law is checked. **No temperature.** | Model/PINN |
| `boundary_points.csv` | 6,000 | x, y, z, t, T | Blade surface, T = 300 K | Model/PINN |
| `initial_condition_points.csv` | 4,000 | x, y, z, t, T | Starting state at t = 0 | Model/PINN |
| `sensor_data.csv` | 400 | sensor\_id, x, y, z, t, T\_measured | Noisy "thermometer" readings (40 sensors × 10 times) | Model/PINN; inverse problem |
| `validation_grid.csv` | 99,000 | x, y, z, t, T\_true | True temperature on a regular grid. **For testing only – never train on it.** | Model team for scoring; UI team for the 3D mesh and heatmap |
| `config.json` | – | – | All parameters, scaling factors and suggested network settings in one place | Everyone |
| `generate_dataset.py` | – | – | The program that creates all the files above | Data & Science |

**Important rule:** the answer key (`validation_grid.csv`) must stay out of training. Otherwise the model can memorise it, and we would not know whether it truly learned the physics.

**Why isn't there one table with temperature at every point?** If we trained on temperature everywhere, it would be an ordinary neural network and the physics would add nothing. The whole point of a PINN is learning from very little labelled data. The full table exists only as the answer key.

## 9. What is `generate_dataset.py`?

It is **a recipe, not data**. It is a short Python program that:

1. defines the material and blade size (the numbers in section 6)
2. defines the exact formula from section 7
3. picks the random points for each file (using Latin Hypercube sampling, which spreads points evenly instead of clumping them)
4. computes the temperature where needed
5. writes every CSV file and `config.json`
6. runs checks (section 10) and prints the results

Why we give it to you as well as the files:

- **Reproducible:** a fixed random seed (42) means everyone gets identical data.
- **Changeable:** to try a different material, more sensors or more noise, edit a number at the top and run it again. That is how we will "keep modifying" the dataset.
- **Transparent:** anyone can see exactly how the data was made.

To run it (Python 3 with NumPy installed):

```
python generate_dataset.py
```

The teammates who only train models do not need to run it; they can just use the CSV files.

## 10. Quality checks already done

- **Boundary check:** the formula gives 300 K on the walls to within about 1e-13 K.
- **Physics check:** using finite differences, the heat equation residual is about 1e-5 K/s, compared with a typical heating rate of about 18 K/s. So the data obeys the law.
- **Temperature range:** about 299 K to 1027 K, realistic for the problem.

## 11. What each teammate should do

**Model / PINN engineer**

1. Load the four training files (collocation, boundary, initial, sensors).
2. Scale the inputs: x, y, z, t to the range 0 to 1, and temperature as (T − 300) / 1000. The scale values are in `config.json`.
3. Build the network: inputs (x, y, z, t), output T. A starting point is 4 hidden layers × 128 neurons with tanh activation.
4. Write the loss from section 5 (autograd for the derivatives, or use DeepXDE).
5. Train with Adam at learning rate 1e-3, then fine-tune with L-BFGS.
6. Score on `validation_grid.csv` with the relative L2 error: ‖T\_pred − T\_true‖ / ‖T\_true‖. A good first target is below 1–2%.
7. Inverse task (Week 3): make α (or k) a trainable value and check whether it reaches 3.2 × 10⁻⁶.

**Frontend / dashboard engineer**

- Use the x, y, z grid in `validation_grid.csv` as the mesh for the 3D view.
- Use the `T_true` column to build the colour heatmap and time slider now; swap in the PINN's predictions later (same column layout).

**Data & Science (me)**

- Maintain the generator and the config.
- Make robustness versions (more or less noise, more or fewer sensors).
- Build the more realistic versions in section 12.

## 12. Limitations and the roadmap

This is a **base** dataset (v0.1) made to prove the pipeline. Be aware of what it is not:

- The blade is a rectangular slab, not a curved airfoil.
- Only heat conduction is modelled. There is no airflow (Navier–Stokes), no convection and no thermal stress.
- The walls are fixed at 300 K, which is unlike a real hot-gas environment.
- The data is synthetic, not measured.

A good score here proves our code works. It does not by itself prove the model would match a real turbine.

| Version | Planned upgrade |
| --- | --- |
| v0.2 | Curved (airfoil-shaped) blade geometry, with a numerical solver for the ground truth |
| v0.3 | Hot-gas convective boundary and a heat source |
| Later | Export of the blade mesh for the Three.js dashboard; CFD-style timing data for the Week 4 speed comparison |
| If provided | Replace synthetic files with real CAD/CFD/sensor data in the same column format |

The next experiments I plan: how few sensors the PINN needs, how much noise it can tolerate, and whether the PINN beats an ordinary neural network trained on the same small data. The last of these is the headline result of the whole project.

## 13. Glossary

- **PINN:** a neural network trained with both data and a physics equation.
- **PDE:** partial differential equation, a law relating how something changes in space and in time.
- **Collocation points:** random points where we check that the network obeys the physics.
- **Boundary condition:** what is forced to happen at the surface of the object.
- **Initial condition:** the state of the system at the start (t = 0).
- **Inverse problem:** using measurements to discover an unknown physical value, such as conductivity.
- **Residual:** how much a proposed solution breaks the equation (zero means it obeys it).
- **Autograd:** PyTorch's automatic calculation of derivatives.
- **Normalisation:** rescaling values to similar sizes so that training is stable.
- **Validation set:** data kept aside only for testing.
- **Noise:** random measurement error, like a real sensor has.
