# Identifiability pre-check, dataset v0.3 (K0, K1)

Script: `identifiability_check.py`. Raw numbers: `identifiability.json`.

## Question
If the conductivity parameters K0 (true 11.4) and K1 (true 0.016) change, do the sensor readings change by more than the sensor noise? If not, the inverse problem cannot work.

## Method
1. Re-ran the v0.3 FEM solver with K0 +-10 % and with K1 +-50 % (4 extra solves plus the base run).
2. Read the temperatures at the 60 sensor locations and 20 times (1,200 readings) and computed sensitivities dT/dK0 and dT/dK1 by central differences.
3. Computed the Cramer-Rao lower bound (Fisher information): the smallest standard error any unbiased estimator could reach, assuming independent Gaussian noise, exact forward model, and known h, T_gas, rho, cp.

## Result 1: the readings do react to the parameters
| Change | RMS change in readings | Max change |
|---|---|---|
| K0 + 10 % | 3.0 K | 6.5 K |
| K1 + 50 % | 5.7 K | 19.8 K |

Both are larger than the 2 K noise level, so both parameters leave a signal.

## Result 2: best achievable error (standard error, % of true value)
| Sensors | Noise | K0 (K1 known) | K0 (K1 unknown) | K1 (K0 unknown) | Correlation K0,K1 |
|---|---|---|---|---|---|
| 5 | 2 K | 0.6 % | 1.4 % | 4.8 % | -0.91 |
| 5 | 10 K | 2.9 % | 7.2 % | 23.8 % | -0.91 |
| 10 | 2 K | 0.5 % | 1.1 % | 3.8 % | -0.91 |
| 10 | 10 K | 2.3 % | 5.7 % | 19.0 % | -0.91 |
| 30 | 2 K | 0.3 % | 0.6 % | 1.6 % | -0.87 |
| 30 | 10 K | 1.5 % | 2.9 % | 8.1 % | -0.87 |
| 60 | 2 K | 0.2 % | 0.4 % | 0.9 % | -0.88 |
| 60 | 10 K | 0.9 % | 1.9 % | 4.7 % | -0.88 |

## What this means
- Both parameters are identifiable in principle with the v0.3 sensors.
- K1 is harder than K0: about 3 times larger relative error. At 5 sensors and 10 K noise, K1 is poorly determined (about 24 %).
- K0 and K1 are strongly negatively correlated (about -0.9): a higher K0 can be partly compensated by a lower K1. Judge the learned k(T) curve, not only the two numbers.
- Error falls roughly as 1/sqrt(number of readings), and scales directly with noise.

## Limits of this check
- These are lower bounds for an ideal estimator. A trained PINN will do worse (optimisation error, network error).
- The analysis is local (linearised around the true values) and assumes h, T_gas, rho and cp are known exactly.
- If the gas-side h is also unknown, k and h will partly confound and these numbers will get worse.
- Noise is assumed independent between readings, as generated.
