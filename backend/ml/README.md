# AeroTwin – PINN / Machine Learning

## 1. Overview

This directory contains the machine learning implementation for AeroTwin.

The current implementation establishes a supervised neural network baseline for temperature prediction using sensor observations.

The baseline will serve as a comparison for future Physics-Informed Neural Network (PINN) development.

## 2. Model Architecture

Implementation: `models/pinn_model.py`

Architecture: **4 → 16 → 16 → 1**

- Input features: 4 (x, y, z, t)
- Hidden layers: 2
- Hidden dimension: 16
- Output features: 1 (temperature)
- Activation: Tanh
- Alternative activation: Sin
- Weight initialization: Xavier uniform
- Bias initialization: Zero

## 3. Training Configuration

Implementation: `backend/ml/train_baseline.py`

| Parameter | Value |
|---|---|
| Training observations | 400 |
| Validation observations | 99,000 |
| Epochs | 2,000 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | MSELoss |
| Random seed | 42 |

Training uses sensor observations only.

Validation is performed separately using `torch.no_grad()`. Validation observations are not used for gradient updates.

## 4. Data Normalization

Configuration: `backend/data/config.json`

Input normalization:

```python
x_normalized = x / 0.05
y_normalized = y / 0.01
z_normalized = z / 0.10
t_normalized = t / 10.0
```

Temperature normalization:

```python
T_normalized = (T - 300) / 1000
```

Inverse normalization:

```python
T = (T_normalized * 1000) + 300
```

The separate `coordinate_normalizer.py` implements MinMax and Z-score normalization with derivative scaling factors.

## 5. Actual Validation Results

Results recovered from the actual Day 6 checkpoint.

### Kelvin metrics

| Metric | Value |
|---|---:|
| MAE | 52.2940216 K |
| MSE | 6087.5766602 K² |
| RMSE | 78.0229263 K |
| Relative L2 | 0.2167033 |

### Normalized metrics

| Metric | Value |
|---|---:|
| MAE | 0.0522940 |
| MSE | 0.00608758 |
| RMSE | 0.0780229 |
| Relative L2 | 0.7607036 |

The Relative L2 values differ because temperature normalization includes a 300 K offset.

## 6. Training Loss Curve

The training script prints loss at epoch 1, every 200 epochs by default, and the final epoch.

The checkpoint does not contain a complete loss-history array. No separate training log was found.

Therefore, the original per-epoch training loss curve cannot currently be reconstructed.

No fabricated loss values or graphs are included.

Future experiments should save loss history at every epoch.

## 7. Saved Checkpoint

Checkpoint: `results/baseline_model.pt`

The checkpoint contains:

- `model_state_dict`
- `model_config`
- `normalization`
- `seed`
- `epochs`
- `learning_rate`
- `training_rows`
- `validation_rows`
- `metrics`

Example loading:

```python
model = PINN(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

## 8. Model Input/Output Interface

Input shape: `(N, 4)`

Input columns:

`[x, y, z, t]`

Output shape: `(N, 1)`

Output represents predicted normalized temperature.

Forward method:

```python
def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    return self.network(inputs)
```

Here, N represents the number of observations.

## 9. PyTorch Autograd Compatibility

The model preserves the PyTorch computation graph.

Existing tests verify:

- Forward-pass output shape.
- Finite predictions.
- Input gradient flow.
- Model parameter gradients.

First-order gradient flow is tested.

Dedicated second-order derivative tests have not yet been added.

## 10. Week 2 DeepXDE / Physics Integration Preparation

Planned work:

1. DeepXDE integration.
2. Temperature derivative calculation using PyTorch autograd.
3. Physics residual implementation.
4. Heat-transfer equation integration.
5. Combined data and physics loss.
6. Comparison against the supervised baseline.

The existing model interface supports future derivative calculations.

Complete physics residuals and DeepXDE integration are not yet implemented.

## 11. Relevant Project Files

| File | Responsibility |
|---|---|
| `models/pinn_model.py` | Neural network architecture |
| `tests/test_pinn_model.py` | PINN model tests |
| `backend/ml/train_baseline.py` | Baseline training |
| `tests/test_baseline_training.py` | Baseline training tests |
| `backend/data/config.json` | Normalization configuration |
| `backend/data/dataset_loader.py` | Dataset loading |
| `backend/data/coordinate_normalizer.py` | Coordinate normalization |
| `results/baseline_model.pt` | Trained checkpoint |

---

**Current Status:** Day 6 supervised baseline completed. Day 7 documentation and model-interface preparation in progress. Week 2 physics integration pending.