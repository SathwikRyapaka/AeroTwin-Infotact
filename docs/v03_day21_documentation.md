# AeroTwin-Infotact — Dataset v0.3 PINN Architecture and Training Report

**Internship:** AeroTwin-Infotact
**Role:** Member 3 — PINN / Machine Learning
**Documentation day:** Day 21
**Dataset version:** v0.3
**Git branch:** Aasish-PINN-ML-AI-Model
**Reference commit:** 6c98a2e

---

## 1. Project Overview

AeroTwin is a physics-informed machine learning project designed to predict temperature distribution in a three-dimensional physical domain.

Dataset v0.3 extends the earlier implementation with temperature-dependent material properties and a nonlinear heat-conduction equation.

The v0.3 PINN combines observed temperature data with physical constraints to improve temperature prediction.

The implementation supports two operating modes:

1. **Forward PINN:** Predicts temperature using known material conductivity parameters.
2. **Inverse PINN:** Predicts temperature while estimating unknown thermal conductivity parameters.

The v0.3 implementation is isolated from the existing v0.1 physics and loss modules to preserve backward compatibility.

### 1.1 Dataset groups

The training loss implementation uses four dataset groups:

| Dataset group | Purpose |
|---|---|
| Sensors | Observed temperature measurements |
| Collocation | Interior points for PDE enforcement |
| Surface | Boundary points and convection conditions |
| Initial | Initial-condition temperature constraints |

The validation dataset is evaluated separately from the training groups.

---

## 2. Forward PINN Architecture

The forward PINN uses a fully connected feedforward neural network implemented using PyTorch.

Source:
- `models/pinn_model.py`
- `backend/ml/train_pinn_v03.py`

### 2.1 Network configuration

| Parameter | Configuration |
|---|---:|
| Input features | 4 |
| Hidden layers | 4 |
| Neurons per hidden layer | 128 |
| Output features | 1 |
| Activation | tanh |
| Weight initialization | Xavier uniform |
| Bias initialization | Zeros |

### 2.2 Input and output

The four input features are:

- x: Spatial coordinate along the x-axis.
- y: Spatial coordinate along the y-axis.
- z: Spatial coordinate along the z-axis.
- t: Time coordinate.

The network maps these inputs to scalar temperature:

\[
(x,y,z,t)\longrightarrow T
\]

The output represents predicted temperature.

### 2.3 Network construction

The shared PINN implementation constructs its layers using:

```python
layers = [
    nn.Linear(in_features, hidden_dim),
    _build_activation(activation)
]

for _ in range(num_hidden_layers - 1):
    layers.extend([
        nn.Linear(hidden_dim, hidden_dim),
        _build_activation(activation)
    ])

layers.append(nn.Linear(hidden_dim, out_features))
```

The network uses Xavier uniform initialization for linear-layer weights and zero initialization for biases.

The forward method passes inputs through the sequential network:

```python
def forward(self, inputs):
    return self.network(inputs)
```

The architecture supports both tanh and sinusoidal activation functions. Day 20 uses tanh.

**Note:** The shared PINN class defaults to 16 hidden neurons and 2 hidden layers. These defaults are overridden by the Day 20 training configuration of 128 neurons and 4 hidden layers.

---

## 3. Inverse PINN Architecture

The inverse PINN uses the shared PINN network together with trainable conductivity parameters.

Source:

`backend/ml/models/inverse_pinn.py`

The verified inverse wrapper configuration is:

| Parameter | Value |
|---|---:|
| Input features | 4 |
| Hidden dimension | 128 |
| Hidden layers | 4 |
| Output features | 1 |
| Activation | tanh |
| Trainable parameters | K0 and K1 |

### 3.1 Inverse parameter estimation

The inverse PINN estimates the unknown conductivity parameters:

\[
K_0,\ K_1
\]

The temperature-dependent conductivity is:

\[
k(T)=K_0+K_1(T-300)
\]

The conductivity parameters are represented using a positivity-preserving logarithmic parameterization:

\[
K_0=K_{0,\mathrm{init}}\exp(\theta_0)
\]

\[
K_1=K_{1,\mathrm{init}}\exp(\theta_1)
\]

Here, \(\theta_0\) and \(\theta_1\) are trainable parameters.

This parameterization ensures that conductivity estimates remain strictly positive.

The inverse wrapper allows conductivity parameters to participate in the same automatic differentiation graph as the temperature prediction and physics residuals.

---

## 4. Temperature-Dependent Material Properties

Dataset v0.3 uses temperature-dependent thermal conductivity and specific heat capacity.

### 4.1 Thermal conductivity

\[
k(T)=K_0+K_1(T-T_{\mathrm{offset}})
\]

### 4.2 Specific heat capacity

\[
c_p(T)=CP_0+CP_1(T-T_{\mathrm{offset}})
\]

The reference temperature offset is:

\[
T_{\mathrm{offset}}=300\ K
\]

### 4.3 Reference material parameters

| Parameter | Reference value | Unit |
|---|---:|---|
| Density, rho | 8190 | kg/m³ |
| CP0 | 435 | J/(kg·K) |
| CP1 | 0.20 | J/(kg·K²) |
| K0 | 11.4 | W/(m·K) |
| K1 | 0.016 | W/(m·K²) |

These are prototype reference values. Supplier datasheet verification is still required.

---

## 5. Governing Physics Equations

### 5.1 Nonlinear heat equation

The v0.3 model uses:

\[
\rho c_p(T)\frac{\partial T}{\partial t}
=
k(T)\nabla^2T+
K_1|\nabla T|^2
\]

Where:

- rho is material density.
- cp(T) is temperature-dependent specific heat.
- k(T) is temperature-dependent conductivity.
- T is temperature.
- t is time.
- The Laplacian represents the second spatial derivatives.
- The gradient term represents the squared temperature-gradient magnitude.

The additional gradient term arises from the temperature dependence of thermal conductivity.

### 5.2 Robin convection boundary condition

The boundary condition is:

\[
k(T)\frac{\partial T}{\partial n}
+h(T-T_{\mathrm{gas}})=0
\]

Where:

- h is the convection heat-transfer coefficient.
- Tgas is surrounding gas temperature.
- n is the outward unit normal.

### 5.3 Initial condition

The initial temperature is:

\[
T(x,y,z,0)=300\ K
\]

---

## 6. Nondimensional Physics Formulation

The v0.3 implementation uses nondimensional spatial, temporal, and temperature variables.

\[
x^*=\frac{x}{L_{\mathrm{ref}}}
\]

\[
y^*=\frac{y}{L_{\mathrm{ref}}}
\]

\[
z^*=\frac{z}{L_{\mathrm{ref}}}
\]

\[
t^*=\frac{t}{t_{\mathrm{ref}}}
\]

\[
T^*=\frac{T-T_{\mathrm{offset}}}{T_{\mathrm{ref}}}
\]

The nondimensional coefficients are:

\[
a=\frac{K_0t_{\mathrm{ref}}}
{\rho CP_0L_{\mathrm{ref}}^2}
\]

\[
b=\frac{K_1T_{\mathrm{ref}}t_{\mathrm{ref}}}
{\rho CP_0L_{\mathrm{ref}}^2}
\]

\[
c=\frac{CP_1T_{\mathrm{ref}}}{CP_0}
\]

The nondimensional strong-form PDE residual is:

\[
r_{\mathrm{PDE}}=
(1+cT^*)T_{t^*}^*
-
\left[
(a+bT^*)\nabla^{*2}T^*
+b|\nabla^*T^*|^2
\right]
\]

The reference coefficient values used in the audited Day 20 configuration are:

| Coefficient | Value |
|---|---:|
| a | 0.31998653 |
| b | 0.44910390 |
| c | 0.45977011 |

The Robin residual uses a fixed reference conductivity of:

\[
K_{0,\mathrm{ref}}=11.4
\]

This preserves residual scaling while conductivity parameters are trainable.

---

## 7. Composite PINN Loss Function

Source:

`models/losses_v03.py`

The v0.3 implementation uses four loss components.

### 7.1 Data loss

Measures the difference between predicted and observed temperatures.

\[
L_{\mathrm{data}}
=
\frac{1}{N_d}
\sum_{i=1}^{N_d}
(T_{\mathrm{pred},i}-T_{\mathrm{observed},i})^2
\]

### 7.2 PDE loss

Penalizes violations of the governing heat equation.

\[
L_{\mathrm{PDE}}
=
\frac{1}{N_p}
\sum_{i=1}^{N_p}r_{\mathrm{PDE},i}^2
\]

### 7.3 Boundary loss

Penalizes violations of the Robin convection boundary condition.

\[
L_{\mathrm{boundary}}
=
\frac{1}{N_b}
\sum_{i=1}^{N_b}r_{\mathrm{BC},i}^2
\]

### 7.4 Initial-condition loss

Ensures the predicted initial temperature satisfies the initial condition.

\[
L_{\mathrm{initial}}
=
\frac{1}{N_i}
\sum_{i=1}^{N_i}
(T_{\mathrm{pred},i}-T_{\mathrm{initial},i})^2
\]

### 7.5 Total composite loss

\[
L_{\mathrm{total}}=
w_dL_{\mathrm{data}}+
w_pL_{\mathrm{PDE}}+
w_bL_{\mathrm{boundary}}+
w_iL_{\mathrm{initial}}
\]

### 7.6 Default versus Day 20 loss weights

The source code defines:

| Loss | DEFAULT_WEIGHTS_V03 |
|---|---:|
| Data | 10 |
| PDE | 1 |
| Boundary | 10 |
| Initial | 10 |

However, the Day 20 checkpoint metadata records the following actual training weights:

| Loss component | Day 20 forward | Day 20 inverse |
|---|---:|---:|
| Data | 2 | 2 |
| PDE | 10 | 10 |
| Boundary | 20 | 20 |
| Initial | 10 | 10 |

The Day 20 checkpoint weights must not be confused with the source-level defaults.

The actual total loss is calculated using the active training weights.

---

## 8. Day 20 Training Configuration

Source:

`backend/ml/train_pinn_v03.py`

The training script supports forward and inverse operating modes.

### 8.1 Actual Day 20 experiment configuration

| Setting | Forward | Inverse |
|---|---:|---:|
| Adam epochs | 2000 | 2000 |
| L-BFGS steps | 50 | 50 |
| Network learning rate | 0.001 | 0.001 |
| Physics learning rate | Not applicable | 0.001 |
| Random seed | 42 | 42 |
| Hidden dimension | 128 | 128 |
| Hidden layers | 4 | 4 |
| Activation | tanh | tanh |

The training process consists of two stages:

1. Adam optimization for 2000 epochs.
2. L-BFGS fine-tuning for 50 steps using a fixed training batch.

The implementation supports separate optimizer parameter groups, gradient clipping, and versioned checkpoint export.

### 8.2 Script defaults versus experiment configuration

The training script has different default arguments for some settings.

| Setting | Script default | Day 20 experiment |
|---|---:|---:|
| Hidden dimension | 128 | 128 |
| Hidden layers | 4 | 4 |
| Activation | tanh | tanh |
| Adam epochs | 2000 | 2000 |
| Network learning rate | 0.001 | 0.001 |
| Physics learning rate | 0.01 | 0.001 |
| L-BFGS steps | 0 | 50 |
| Random seed | 42 | 42 |

The Day 20 values are taken from the previously audited checkpoint metadata and training records.

**Important:** The standalone `backend/ml/train_inverse.py` is a separate inverse trainer. Its configuration should not be confused with the Day 20 anchored inverse experiment.

---

## 9. Forward PINN Convergence Results

Source experiment:

`results/pinn_v03_lbfgs/`

Training history:

`results/pinn_v03_lbfgs/pinn_v03_training_history.csv`

The forward model was trained for 2000 Adam epochs, followed by 50 L-BFGS steps.

### 9.1 Adam convergence

| Metric | Value |
|---|---:|
| Initial total loss | 53.9842 |
| Final Adam total loss | 0.1319115 |
| K0 estimate | Approximately 11.4 |
| K1 estimate | Approximately 0.016 |

The total Adam loss decreased substantially during training.

The forward model uses fixed conductivity reference parameters.

---

## 10. Inverse PINN Convergence Results

Source experiment:

`results/pinn_v03_inverse_anchored/`

Training history:

`results/pinn_v03_inverse_anchored/pinn_v03_training_history.csv`

### 10.1 Adam convergence

| Metric | Value |
|---|---:|
| Initial total loss | 53.9842 |
| Final Adam total loss | 0.0948688 |
| Initial K0 | 11.4 |
| Initial K1 | 0.016 |
| Final Day 20 checkpoint K0 | 12.66277 |
| Final Day 20 checkpoint K1 | 0.01882559 |

The inverse model reduced its training loss, but its estimated conductivity parameters drifted away from the reference values.

The final checkpoint estimates differ from the last Adam history values because L-BFGS fine-tuning occurred after Adam.

### 10.2 Conductivity recovery errors

| Parameter | Reference | Estimated | Relative error |
|---|---:|---:|---:|
| K0 | 11.4 | 12.66277 | 11.08% |
| K1 | 0.016 | 0.01882559 | 17.66% |

The target was less than 5% relative error.

**Result: The inverse conductivity recovery does not meet the target.**

Although the inverse model was initialized at the reference values, optimization did not preserve accurate conductivity identification.

This indicates that low training loss alone does not guarantee accurate recovery of unknown physical parameters.

---

## 11. Day 20 Physics Residual Results

The following residuals are from the final logged Adam epoch, before L-BFGS fine-tuning.

### 11.1 Forward residuals

| Component | RMS |
|---|---:|
| PDE | 0.04669364 |
| Boundary | 0.07265798 |
| Initial | 0.02018221 |
| Data | 0.01502822 |
| Combined physics RMS | 0.08869498 |
| Weighted total loss | 0.13191150 |

### 11.2 Inverse residuals

| Component | RMS |
|---|---:|
| PDE | 0.04282167 |
| Boundary | 0.05944148 |
| Initial | 0.02375300 |
| Data | 0.01058332 |
| Combined physics RMS | 0.07701421 |
| Weighted total loss | 0.09486880 |

### 11.3 Residual interpretation

The residual values indicate how closely the model satisfies the individual physics constraints at the final logged Adam epoch.

**Important limitation:** These are pre-L-BFGS residual measurements.

They must not be described as residuals calculated after the final L-BFGS optimization.

---

## 12. Validation Results

The forward and inverse models were evaluated on 280,544 validation nodes.

### 12.1 Validation metrics

| Metric | Forward PINN | Inverse PINN |
|---|---:|---:|
| MAE | 9.9115 K | 10.4930 K |
| RMSE | 15.8368 K | 16.0580 K |
| Relative L2 | 2.56% | 2.60% |
| Validation nodes | 280,544 | 280,544 |

### 12.2 Prediction temperature ranges

| Model | Minimum prediction | Maximum prediction |
|---|---:|---:|
| Forward | 209.23 K | 1154.64 K |
| Inverse | 203.32 K | 1132.87 K |

The validation metrics show that both models produce temperature predictions with measurable error.

The forward model performs slightly better than the inverse model across the reported validation metrics.

However, these metrics alone do not establish that all physical behavior is accurately captured.

---

## 13. Day 20 Checkpoint Artifacts

The final Day 20 checkpoints are stored at:

```text
results/pinn_v03_final_day20/
    forward_pinn_v03_final.pt
    inverse_pinn_v03_final.pt
    checkpoint_metadata.json
```

The checkpoint metadata records the model configuration, training settings, loss weights, and evaluation results.

The source training directories include:

```text
results/pinn_v03_lbfgs/
results/pinn_v03_inverse_anchored/
```

These artifacts are preserved and must not be overwritten during documentation or validation work.

---

## 14. Known Limitations

The Day 20 audit identified several unresolved issues.

### 14.1 Inverse conductivity recovery

The inverse estimates do not meet the target of less than 5% relative error.

Further identifiability experiments and parameter estimation improvements are required.

### 14.2 Early-time temperature undershoot

Cold-side temperature undershoot occurs approximately during the first 0–2 seconds.

This indicates that early-time prediction accuracy requires further investigation.

### 14.3 Missing prediction endpoint

A `/predict` backend endpoint connected to the Day 20 checkpoints has not yet been implemented.

### 14.4 Geometry coordinate mismatch

The backend and frontend geometry coordinate systems require alignment.

Dataset v0.3 uses metre-space coordinates.

### 14.5 Missing validation parity plot

A parity plot using actual validation nodes is still required to visualize predicted versus observed temperatures.

### 14.6 Missing supervised baseline

A v0.3 supervised learning baseline has not yet been implemented.

This baseline will help compare the contribution of physics-informed learning against data-only learning.

### 14.7 Additional testing

The checkpoint exporter and standalone inverse trainer require additional end-to-end testing.

### 14.8 Material-property verification

The linear temperature-dependent material-property models are prototype assumptions.

Their values and validity ranges require verification against supplier datasheets.

### 14.9 Physical temperature limitation

The peak validation temperature is approximately 1175.5 K.

This exceeds the approximately 970 K Inconel 718 service limit noted in the project audit.

The physical implications of these predictions must be investigated.

---

## 15. Future Improvements

The following activities are proposed for subsequent development stages:

1. Improve inverse conductivity identifiability.
2. Investigate alternative inverse optimization strategies.
3. Improve early-time temperature prediction.
4. Implement the missing prediction endpoint.
5. Align frontend and backend geometry coordinates.
6. Generate a validation parity plot using actual validation nodes.
7. Develop a v0.3 supervised baseline.
8. Add end-to-end checkpoint exporter tests.
9. Add end-to-end standalone inverse trainer tests.
10. Verify material properties against supplier documentation.
11. Investigate predictions exceeding the specified material service-temperature limit.

These are proposed improvements, not completed implementations.

---

## 16. Overall Technical Assessment

### 16.1 Completed and verified

- Dataset v0.3 PINN architecture implemented.
- Shared PyTorch PINN network implemented.
- Forward training implemented.
- Inverse training implemented.
- Temperature-dependent conductivity and specific heat included.
- Nonlinear heat equation implemented.
- Robin convection boundary condition implemented.
- Four-component composite loss implemented.
- Day 20 forward and inverse checkpoints exported.
- Validation metrics recorded.
- 280,544 validation nodes evaluated.
- v0.1 implementations preserved.

### 16.2 Unresolved

- Inverse conductivity recovery target not achieved.
- Early-time cold-side undershoot remains.
- Prediction endpoint not connected.
- Frontend/backend coordinate mismatch remains.
- Validation parity plot missing.
- Supervised baseline missing.
- Additional end-to-end tests required.
- Material-property assumptions require verification.

### 16.3 Final assessment

**FUNCTIONALLY WORKING BUT NEEDS VALIDATION**

The v0.3 PINN implementation supports forward temperature prediction and inverse conductivity estimation.

The Day 20 results demonstrate substantial reduction in training loss and provide quantitative validation metrics.

However, accurate inverse conductivity recovery and several integration and physical-validation requirements remain unresolved.

The system should therefore not be described as fully validated or production-ready.

---

## 17. References

Primary implementation files:

- `models/pinn_model.py`
- `models/losses_v03.py`
- `backend/ml/models/inverse_pinn.py`
- `backend/ml/train_pinn_v03.py`
- `backend/ml/train_inverse.py`
- `scripts/export_day20_checkpoints.py`

Experiment artifacts:

- `results/pinn_v03_lbfgs/`
- `results/pinn_v03_inverse_anchored/`
- `results/pinn_v03_final_day20/`

This report documents the audited Day 20 implementation and results as part of the Day 21 internship documentation task.
