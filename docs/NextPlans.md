# AeroTwin – Next Steps Plan (after Dataset v0.3)

What the team is going to do next, in order, and why. This is a proposal from the Data & Science side. The order can change once the first PINN results arrive.

## 1. Where we are now

| Done | Status |
| --- | --- |
| v0.1 box dataset with exact answer | Done |
| v0.2 curved blade, hot-gas convection, FEM answer key | Done |
| v0.3 temperature-dependent conductivity and heat capacity, 12 sensor files (5/10/30/60 sensors × 0/2/10 K noise) | Done |
| Loss-function report and team guide | Done |
| A PINN trained on any of the data | **Not done yet** |

The biggest gap is the last row. Until a PINN is trained and compared with validation\_nodes.csv, we do not know whether the data, the loss formulas or the scaling have problems.

## 2. The plan, step by step

### Step 1: Verify the loss formulas on the true solution (about 1 day)

**Goal:** prove the formulas and the scaling are correct before any training.

- Take the true temperatures from the answer key and compute the heat-law residual and the surface residual numerically.
- Both should be close to zero. If not, the formula, the scaling or the dataset has a bug.
- Also check that surface normals point outward: on the heated surface the temperature gradient along the normal should be positive, and at the cooled root negative.

**Owner:** Data & Science, with the model teammate.\
**Done when:** residuals are small and the result is written in one short note.

### Step 2: First PINN on v0.3 (about 3 to 5 days)

**Goal:** a first working PINN and a first error number.

- Use the nondimensional scaling (L = 0.01 m, t\* = t/10 s, T\* = (T − 300)/1000).
- Train on collocation\_points, surface\_points, initial\_condition\_points and **sensors\_30\_noise02K.csv**.
- Network: 4 hidden layers × 128 neurons, tanh activation, Adam then L-BFGS.
- Start loss weights: PDE 1, surface 10, initial 10, sensors 10.
- Report relative L2 error against validation\_nodes.csv, for t > 0 separately.

**Owner:** Model team.\
**Done when:** a training curve for each loss term and one error number are shared.\
**First target:** below 5% error. Later target: 1 to 2%.

### Step 3: Debug and improve the model (about 1 week)

If the error is high, try these in order:

1. Rebalance the loss weights.
2. Add collocation points where the residual is largest, such as the thin leading and trailing edges.
3. Try Fourier features or sine activations.
4. Try hard-coding the initial condition into the network output.
5. Use float64 for the derivatives if training is noisy.

**Owner:** Model team, with Data & Science reviewing the datasets.

### Step 4: Sensor study, the headline result (about 3 days)

**Goal:** answer “how few sensors are enough?”, the main claim of a PINN project.

- Train the same model on the 5, 10, 30 and 60 sensor files, at 0, 2 and 10 K noise (12 runs).
- Plot error against number of sensors, one curve per noise level.
- Compare with a plain neural network trained only on the sensors (no physics). The gap between the two is the value of the PINN.

**Owner:** Model team runs the training; Data & Science makes the plots and explains the result.

### Step 5: Inverse problem (about 3 days)

**Goal:** discover the material properties from sensors.

- Make K0 and K1 trainable. True values are 11.4 and 0.016.
- Report how close the network gets, and how that changes with sensor count and noise.

**Owner:** Model team.

### Step 6: Dashboard connection (in parallel)

- The frontend team loads mesh\_surface\_viewer.json for the 3D heatmap now.
- Later, replace the answer-key frames with PINN predictions, and show the error next to them.

**Owner:** Frontend team. Data & Science supports the data format.

### Step 7: Dataset v0.4, more realism (after the first results)

Candidates, in suggested order:

1. **Thermal barrier coating:** a thin ceramic layer on the surface. This is common in real blades and makes the temperature gradient much steeper.
2. **Several operating scenarios:** different gas temperatures and ramp rates, so the PINN is tested on cases it did not train on.
3. **Better gas-side model:** h and T\_gas based on a real reference instead of made-up values.
4. **Cooling holes or internal passages.**
5. **Thermal stress,** since the project statement mentions it. This is a larger extension that adds new equations.

**Owner:** Data & Science.

### Step 8: Data quality fixes (small, along the way)

- Check the k(T) and cp(T) approximations against a supplier datasheet for the real alloy.
- Compare v0.3 temperatures with the NASA reference file already in docs/.
- Add a short data dictionary that explains every column.
- Add an automatic check script that tests files for missing values and out-of-range points.

## 3. Suggested timeline

| Step | Rough time | Depends on |
| --- | --- | --- |
| 1. Verify formulas | 1 day | none |
| 2. First PINN | 3 to 5 days | Step 1 |
| 3. Improve model | about 1 week | Step 2 |
| 4. Sensor study | 3 days | Step 3 |
| 5. Inverse problem | 3 days | Step 3 |
| 6. Dashboard | parallel | Step 2 |
| 7. v0.4 data | after Step 3 | first results |
| 8. Quality fixes | along the way | none |

The times are estimates, not commitments, and depend on how much time teammates have.

## 4. Who does what

| Role | Main tasks |
| --- | --- |
| Data & Science | Steps 1, 7, 8, plots for Step 4, dataset support |
| Model team | Steps 2, 3, 4, 5 |
| Frontend team | Step 6 |

## 5. Decisions the team needs to make

1. Will real CAD, CFD or sensor data be provided? If yes, v0.4 should match its format instead of adding more synthetic realism.
2. Is thermal stress required, or only temperature?
3. Which framework: plain PyTorch or DeepXDE?
4. Which error target counts as success for the mid-project review?
5. How should large data files be shared with the team?

## 6. Risks

| Risk | What to do |
| --- | --- |
| PINN does not converge on the curved blade with the surface condition | Start with v0.1 (exact answer) to test the code, then move to v0.2, then v0.3 |
| The loss terms differ a lot in size | Use the nondimensional scaling and tune weights |
| Thin edges have steep gradients and are hard to learn | Add more points there |
| Material values are approximate | Verify with a datasheet before final report |
| Time runs out | Finish Steps 1 to 4 first, since they give the main result |

## 7. Honest limits to keep in mind

- All data so far is synthetic. A good score proves the method works, not that it matches a real turbine.
- The loss code has not been run on a trained network yet.
- The gas conditions are assumed, not measured.
- v0.3 temperatures go beyond the normal service range of Inconel 718, so it is a demonstration material.

## 8. Minimum success for the mid-project review

A short list of things that would count as a good result:

- Loss formulas verified on the true solution (Step 1).
- One trained PINN with an error number on validation data (Step 2).
- One plot of error against number of sensors (Step 4).
- The dashboard showing the 3D blade with temperatures (Step 6).
