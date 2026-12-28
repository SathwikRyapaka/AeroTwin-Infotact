# AeroTwin – Inverse Problem Report (Inverse Discovery of Material Conductivity)

Project task: *“Inverse Problem Solving: Inject mock sensor data. Train the PINN to perform ‘Inverse Discovery’, determining unknown physical parameters (like the material’s exact thermal conductivity) purely from the data.”*

This report explains the task, the maths, how it maps onto our v0.3 files, the experiments to run, the expected difficulties and what the final deliverable should contain. It is written for the whole team.

## 1. The idea in plain words

**Forward problem (what v0.1 to v0.3 solved):** we know the material (k, ρ, cp), the gas and the starting state. We compute the temperature everywhere. The FEM solver does this to make the answer key.

**Inverse problem (this task):** we do **not** know the material property. We only have temperature readings from a few sensors. We ask: *which value of the property makes the physics agree with the readings?*

An analogy: you heat a metal rod, read a few thermometers, and from how fast the heat travels you work out how well the metal conducts. A PINN does this automatically, by treating the unknown property as one more number to learn.

## 2. What is unknown and what is known in our dataset

| Item | Status in the inverse task |
| --- | --- |
| Heat equation form | Known |
| Density ρ = 8190 kg/m³ | Known |
| Heat capacity cp(T) = 435 + 0.20·(T − 300) | Known (assumed in this first version) |
| Gas temperature T\_gas and heat-transfer coefficient h | Known (given as functions) |
| Initial temperature, 300 K | Known |
| **Conductivity k(T) = K0 + K1·(T − 300)** | **Unknown: K0 and K1 are learned** |
| Sensor readings | Given (noisy) |

True values used to generate the data: **K0 = 11.4 W/m·K and K1 = 0.016 W/m·K²**. The network must not be told these. They are only for scoring the result afterwards.

## 3. The mock sensor data (already prepared)

The sensor files in the v0.3 dataset are the “injected mock sensor data” the task asks for.

| File pattern | Meaning |
| --- | --- |
| sensors\_05\_noiseMMK.csv | 5 sensors × 20 readings |
| sensors\_10\_noiseMMK.csv | 10 sensors |
| sensors\_30\_noiseMMK.csv | 30 sensors |
| sensors\_60\_noiseMMK.csv | 60 sensors (40 inside, 20 on the surface) |

MM is the noise level: 00, 02 or 10 K. Columns: sensor\_id, x, y, z, t, T\_measured, on\_surface. Smaller sensor sets are subsets of larger ones, so results across sensor counts are comparable.

How the mock data was made: the FEM solver ran with the true K0 and K1, temperatures were read at the sensor nodes at 20 times between 0.5 s and 10 s, and Gaussian noise of 0, 2 or 10 K was added.

**Do not train on validation\_nodes.csv.** It is the answer key and is only for scoring the predicted temperature field.

## 4. The mathematics

### 4.1 Trainable parameters

The network T\_θ(x, y, z, t) has its usual weights θ. We add two more learnable numbers, **K0 and K1**. They appear inside the physics residuals:

r\_pde = ρ·cp(T)·T\_t − \[ k(T)·(T\_xx + T\_yy + T\_zz) + K1·(T\_x² + T\_y² + T\_z²) \], with k(T) = K0 + K1·(T − 300) r\_bc = k(T)·(∂T/∂n) + h·(T − T\_gas)

### 4.2 The training problem

Minimise, over both the network weights and the two parameters:

Loss = w\_pde·L\_pde + w\_bc·L\_bc + w\_ic·L\_ic + w\_data·L\_data

Nothing about the loss changes except that K0 and K1 are now variables. The sensor term L\_data is essential here. Without sensor data, any K0 that makes the network satisfy the physics would be accepted, so the property could not be pinned down.

### 4.3 Why the PINN can find k

The sensors fix the temperature at a few places and times. The heat equation links how fast the temperature changes (T\_t) to how curved it is (T\_xx and so on) multiplied by k. If the guessed k is too small, the network can match the physics only by heating more slowly than the sensors show. If it is too large, the opposite. Matching both the physics and the sensors is only possible near the right k.

### 4.4 Parameterisation (important for training)

- Use a positive transform so conductivity can never become negative: K0 = K0\_ref · exp(θ0), where θ0 is the learned number.
- K1 is small compared with K0 (about 0.016 against 11.4). Learn it in a scaled form, for example K1 = 0.01 · θ1, so both learned numbers are of order 1.
- **Start the guesses away from the truth** (for example K0 = 8 or 15, K1 = 0) so the result is not cheating. Try several starting values.
- Use a separate, larger learning rate for K0 and K1 than for the network weights, or train the network first and release the parameters afterwards.

### 4.5 Nondimensional form

With the scaling in the loss-function report (L = 0.01 m, τ = 10 s, ΔT = 1000 K), the heat equation becomes:

(cp/cp0)·T\*\_t = a·(k/K0)·∇*²T* + b·|∇*T*|², with a = τ·K0/(ρ·cp0·L²) and b = τ·K1·ΔT/(ρ·cp0·L²)

So a is proportional to K0 and b is proportional to K1. In the true material, a is about 0.32 and b is about 0.45. Learning these two dimensionless numbers is the same task, and a and b are the numbers that the network actually feels. Report K0 and K1 from them at the end.

## 5. What can go wrong (identifiability)

Identifiability means: do the data contain enough information to find the parameter at all?

1. **K1 is much harder to find than K0.** K1 only shows up through the temperature dependence of k, which matters most at high temperature. With noise and few sensors, K1 may be poorly determined even when K0 is found well. Expect that.
2. **K0 and K1 can trade off.** Different pairs can give a similar k(T) over the temperature range in the data. A better test of success is how close the whole curve k(T) is to the truth, not only each number alone.
3. **k and h are confounded.** If h were unknown as well, a larger h with a larger k can look like a smaller h with a smaller k. That is why h and T\_gas are treated as known here. Adding an unknown h scale factor is an extension (Stage C below).
4. **Sensors only see part of the blade.** If all sensors sit in the thick middle, they see little of the hot edges.
5. **Noise.** With 10 K noise and few sensors, the estimate will have a visible error. This is expected, and the size of the error is the result.
6. **The data come from the same model we then fit.** The mock data come from the same type of equation the network uses, so this is an easier situation than a real one. A good result shows the method works, not that it will work on a real turbine with unknown physics.
7. **cp(T) is assumed known.** If cp were wrong, the learned k would absorb the error.

## 6. Experimental plan

### Stage A: one unknown, K0 only

Fix K1 = 0.016 and learn only K0. This is the simplest case and should work first. Use sensors\_30\_noise02K.csv. Target: K0 within 5% of 11.4.

### Stage B: two unknowns, K0 and K1

Learn both. This is the main result of the task.

### Stage C (optional): add a heat-transfer scale

Learn a factor s, with h\_effective = s · h. This tests whether k can still be found when the gas side is uncertain. Expect k and s to be partly confounded and to need surface sensors.

### Study grid for Stage B

Run each case with at least three different random starting points and report the mean and the spread.

|  | 0 K noise | 2 K noise | 10 K noise |
| --- | --- | --- | --- |
| 5 sensors | run | run | run |
| 10 sensors | run | run | run |
| 30 sensors | run | run | run |
| 60 sensors | run | run | run |

That is 12 cases × 3 starts = 36 trainings. Do the 30-sensor, 2 K case first, to check that the code works.

### Control experiments

- **No-physics control:** train a plain network on the sensors only. It has no k to learn, which shows that the physics term is what makes the discovery possible.
- **Wrong-physics check:** deliberately use a wrong cp and see how much the learned k shifts. This shows how sensitive the result is to the assumed values.

## 7. How success is measured

| Metric | Definition |
| --- | --- |
| Parameter error | \|K0\_learned − 11.4\| / 11.4, and the same for K1 |
| Curve error | mean over T from 300 to 1200 K of \|k\_learned(T) − k\_true(T)\| / k\_true(T) (more meaningful than either number alone) |
| Temperature accuracy | relative L2 error of the predicted field against validation\_nodes.csv for t > 0 |
| Spread | standard deviation of the learned values over the three starting points |
| Final loss terms | each of the four terms, so a good fit is not hiding a broken term |

Suggested targets: K0 within 5%, the curve k(T) within 10%, field error below 5%. These are goals, not guarantees. Untested.

## 8. Reference code sketch (not yet run)

The sketch below shows only what changes compared with the forward loss. It has **not** been run on a trained model, so test it first.

```python
import torch, torch.nn as nn

class Inverse(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net                                   # T*(x*, y*, z*, t*)
        self.theta0 = nn.Parameter(torch.tensor(0.3))    # K0 = 11.4 * exp(theta0): deliberately off the truth
        self.theta1 = nn.Parameter(torch.tensor(0.0))    # K1 = 0.01 * theta1
    def K0(self): return 11.4 * torch.exp(self.theta0)
    def K1(self): return 0.01 * self.theta1

# inside pde_residual and bc_residual, replace constants K0, K1 by model.K0(), model.K1()
# optimiser: separate learning rates
opt = torch.optim.Adam([
    {'params': model.net.parameters(), 'lr': 1e-3},
    {'params': [model.theta0, model.theta1], 'lr': 1e-2},
])
# log K0, K1 every 100 steps and plot them against iterations
```

The initial value theta0 = 0.3 gives K0 of about 15.4, which is wrong on purpose. Do not initialise at the true value.

## 9. Pre-check for the data team (recommended)

Before training, check with the forward FEM solver whether the sensor data are sensitive to the parameter at all:

1. Rerun the solver with K0 changed by ±10%.
2. Compare the sensor readings with the originals.
3. If the changes are much smaller than the noise (2 K), the parameter cannot be recovered with that sensor set, and no training will fix it.

The same test with K1 changed by ±50% shows whether K1 is realistic to find. This costs only a few solver runs.

## 10. Deliverables

1. The trained inverse PINN code, committed.
2. A plot of K0 and K1 against training iterations, converging towards the true values.
3. The 12-case table of parameter error (mean and spread).
4. A plot of error against number of sensors, one curve per noise level.
5. A plot of the learned and true k(T) curves.
6. A short written discussion: what was found, which parameter was hard, what the limits are.

## 11. Honest limits

- The data are synthetic, generated from the same physics model the network uses.
- The k(T) and cp(T) lines are approximations, not datasheet values.
- No PINN has been trained yet. The code sketch and the target numbers are untested.
- The gas side (h and T\_gas) is assumed known.
- The real project data, if provided later, will contain unmodelled effects, so the same method may give less accurate results.

## 12. Glossary

- **Inverse problem:** finding unknown causes or parameters from observed effects.
- **Inverse discovery:** the project’s name for learning a material property with a PINN.
- **Identifiability:** whether the data contain enough information to determine the parameter.
- **Trainable parameter:** a number the optimiser adjusts, like a weight.
- **Mock sensor data:** synthetic sensor readings with added noise.
- **Confounding:** two parameters having similar effects, so they cannot be separated.
