# AeroTwin – Identifiability Report for the Inverse Problem (Dataset v0.3)

Can the sensor data tell us the material’s conductivity? This report explains the question, the method, the results and what they mean for the inverse-PINN work. It is written for the whole team, including people who have not seen the code.

## 1. Summary

- **Question:** in dataset v0.3, do the noisy sensor readings contain enough information to determine the conductivity parameters K0 (true 11.4 W/m·K) and K1 (true 0.016 W/m·K²)?
- **Answer:** yes, in principle. A 10% change in K0 moves the readings by about 3.0 K on average, and a 50% change in K1 moves them by about 5.7 K. Both are larger than the 2 K sensor noise.
- **Best achievable accuracy** (ideal estimator): about 0.6% error on K0 and 1.6% on K1 with 30 sensors and 2 K noise. With only 5 sensors and 10 K noise, K1 can only be found to about 24%.
- **K1 is harder than K0**, and the two are strongly tied together (correlation about −0.9), so we should judge the learned conductivity curve k(T), not just the two numbers.
- These numbers are a ceiling. A trained PINN will do worse.

## 2. What “identifiability” means

Identifiability asks: **do the data contain enough information to determine the unknown number?**

Example: a bag of identical coins weighs 50 g with 10 coins, so each coin weighs 5 g. That is identifiable. If the bag holds two different coin types and only the total weight is known, many combinations give the same total, so the individual weights are not identifiable.

In our project the unknowns are K0 and K1 and the “scale” is the set of sensors.

Two things can go wrong:

1. **Too little sensitivity:** changing the parameter changes the readings by less than the noise, so the effect is invisible.
2. **Parameters that hide each other:** two parameters have nearly the same effect on the readings, so only a combination of them can be found.

This matters because the task statement asks the PINN to determine material properties “purely from the data”. If the data cannot support that, no model can succeed, and a “discovered” value would be luck. Checking this first saves days of training time.

## 3. Setup

**Model:** the v0.3 physics. Conductivity k(T) = K0 + K1·(T − 300), heat capacity cp(T) = 435 + 0.20·(T − 300), density 8190 kg/m³. Convective surface condition with the given h and T\_gas. All of these, apart from K0 and K1, are treated as known.

**Data used:** the 60-sensor file with no noise (`sensors_60_noise00K.csv`): 60 sensors × 20 times = 1,200 readings. The smaller sensor sets are the first 5, 10 and 30 sensors of the same file, so results across sensor counts are consistent.

**Noise model:** independent Gaussian noise with standard deviation σ = 2 K or 10 K on each reading.

## 4. Method

### 4.1 Perturbation runs

The v0.3 finite-element solver was re-run five times:

| Run | K0 | K1 |
| --- | --- | --- |
| Base (true) | 11.4 | 0.016 |
| K0 up | 12.54 (+10%) | 0.016 |
| K0 down | 10.26 (−10%) | 0.016 |
| K1 up | 11.4 | 0.024 (+50%) |
| K1 down | 11.4 | 0.008 (−50%) |

The temperature at each sensor location and time was read from each run (nearest mesh node, time frames every 0.1 s).

### 4.2 Sensitivities

The sensitivity of each reading to a parameter is the change in temperature per unit change in the parameter, by central differences:

S\_K0 = \[T(K0 + Δ) − T(K0 − Δ)\] / (2Δ), and the same for K1.

This is a vector with 1,200 entries per parameter, one for every sensor reading.

### 4.3 Best possible accuracy (Cramér–Rao bound)

For independent Gaussian noise σ, the Fisher information matrix is F = JᵀJ / σ², where J has the two sensitivity vectors as columns. The covariance of any unbiased estimator is at least F⁻¹. Therefore:

- **One unknown, others known:** standard error ≥ σ / √(Σ S²)
- **Two unknowns:** the standard errors are the square roots of the diagonal of F⁻¹, and the correlation comes from its off-diagonal entry.

In plain words: the bound gets smaller when readings are more sensitive to the parameter, when there are more readings and when the noise is lower.

### 4.4 Worked example (rough check)

A 10% change in K0 is 1.14 W/m·K and moves the readings by about 3.0 K (rms). So the typical sensitivity is about 3.0 / 1.14 ≈ 2.6 K per W/m·K. With 30 sensors there are 600 readings, so:

standard error ≈ 2 K / (2.6 × √600) ≈ 0.031 W/m·K, which is about 0.3% of 11.4.

This matches the table below (0.3% for 30 sensors, 2 K noise, K1 known), which is a useful sanity check on the calculation.

## 5. Results

### 5.1 Do the readings react?

| Change | RMS change in readings | Largest change |
| --- | --- | --- |
| K0 + 10% | 3.0 K | 6.5 K |
| K1 + 50% | 5.7 K | 19.8 K |

Sensor noise: 2 K or 10 K. At 2 K noise the signal is clearly above the noise for both parameters. At 10 K noise, a single reading cannot show the change, so identification relies on averaging over many readings.

### 5.2 Best possible accuracy (standard error as % of the true value)

| Sensors | Noise | K0 (K1 known) | K0 (K1 unknown) | K1 (K0 unknown) | Correlation K0, K1 |
| --- | --- | --- | --- | --- | --- |
| 5 | 2 K | 0.6 | 1.4 | 4.8 | −0.91 |
| 5 | 10 K | 2.9 | 7.2 | 23.8 | −0.91 |
| 10 | 2 K | 0.5 | 1.1 | 3.8 | −0.91 |
| 10 | 10 K | 2.3 | 5.7 | 19.0 | −0.91 |
| 30 | 2 K | 0.3 | 0.6 | 1.6 | −0.87 |
| 30 | 10 K | 1.5 | 2.9 | 8.1 | −0.87 |
| 60 | 2 K | 0.2 | 0.4 | 0.9 | −0.88 |
| 60 | 10 K | 0.9 | 1.9 | 4.7 | −0.88 |

The plot `results/identifiability_plot.png` shows the two right-hand columns against number of sensors.

## 6. Interpretation

1. **Both parameters are identifiable in principle.** The readings respond clearly to each.
2. **More sensors help, steadily.** Moving from 5 to 60 sensors (12 times more) cuts the error by roughly 3 to 5 times. The trend is close to the 1/√(number of readings) rule, but not exact, because sensors are not equally informative and the smaller sets are not random subsets of the blade.
3. **Noise scales the error directly.** 10 K noise gives about 5 times the error of 2 K noise.
4. **K1 is harder than K0**, with about 3 times the relative error. Its effect comes only through the temperature dependence of k, which is a second-order effect compared with K0.
5. **K0 and K1 compensate for each other.** The correlation of about −0.9 means a higher K0 can be partly offset by a lower K1 and give almost the same readings. This is the “two coin types, one total weight” situation. A learned pair such as K0 = 11.8, K1 = 0.013 may look wrong for each number but still give a nearly correct k(T) curve.
6. **Knowing K1 helps K0 a lot.** The K0 error with K1 known is about half the error with K1 unknown. That is why Stage A (K0 only) of the inverse plan should work more easily than Stage B.

## 7. How to use these results

**As benchmarks for the inverse PINN.** If the PINN’s error on K0 with 30 sensors and 2 K noise is about 0.6%, it is close to the best possible. If it is 10%, the method (not the data) is the limit, and there is room to improve training. The bound tells us how much of an error is unavoidable.

**As the success measure.** Report K0 and K1 errors together with the error of the whole curve k(T) over 300–1200 K, because the pair is correlated.

**To choose sensor counts.** For useful K1 estimates, the table suggests at least 30 sensors at 2 K noise. With 10 K noise, even 60 sensors give about 5% error on K1.

**To plan sensor placement.** The current sensors are random. A set chosen where the readings are most sensitive (for example the hot, thin edges) should do better. This is a possible later experiment.

## 8. Limits of this analysis

- **It is a lower bound.** A trained PINN has optimisation error and network error, so it will not reach these values.
- **It is local.** The bound is linearised around the true values. For large changes in K0 or K1 the sensitivities can differ.
- **Everything else is assumed known.** h, T\_gas, the cp(T) line, density and the initial condition are treated as exact. If h is also uncertain, k and h will partly compensate for each other and the real accuracy will be worse. This case has not been analysed yet.
- **The model is perfect.** The mock data come from the same type of equation as the model, so there is no model error. Real data would have it.
- **Noise is simple.** It is independent Gaussian noise with a fixed size. Real sensors can have bias, drift and correlated errors.
- **Numerical error.** The solver is accurate to about 1% overall (mesh check). The differences used here are small, so some solver error could remain in the sensitivities, though it largely cancels in central differences.
- **The data are synthetic.** The k(T) and cp(T) values are approximations, not datasheet values.

## 9. Next steps

1. Train Stage A of the inverse PINN (K0 only, 30 sensors, 2 K noise) and compare its error with the bound of about 0.3%.
2. Train Stage B (K0 and K1) and compare with the bounds of 0.6% and 1.6%.
3. Extend the analysis with an unknown h scale factor (Stage C), to see how much k and h hide each other.
4. Try a better sensor layout and see how much the bound improves.

## 10. Files

| File | Purpose |
| --- | --- |
| identifiability\_check.py | Runs the five solves and computes the bounds |
| results/identifiability.json | All numbers |
| results/identifiability\_results.md | Short summary with tables |
| results/identifiability\_plot.png | Plot of the bound against sensor count |

## 11. Glossary

- **Identifiability:** whether the data contain enough information to determine a parameter.
- **Sensitivity:** how much a reading changes when a parameter changes by one unit.
- **Standard error:** the typical size of an estimate’s error.
- **Cramér–Rao bound:** the smallest standard error any unbiased method can achieve with the given data and noise.
- **Fisher information:** a number (or matrix) measuring how much the data tell us about the parameters.
- **Correlation (−0.9):** the parameters trade off against each other, so they are hard to separate.
- **Central difference:** estimating a derivative by changing the parameter up and down and dividing the change in the result by the total change in the parameter.
- **Noise (σ):** random sensor error, 2 K or 10 K here.
