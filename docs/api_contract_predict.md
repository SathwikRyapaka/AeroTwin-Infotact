# AeroTwin `POST /predict` API Contract

This document defines the contract between the FastAPI `/predict` endpoint (`backend/app/routers/predict.py`) and the PyTorch PINN inference engine (`backend/ml/pinn_service.py`).

## Endpoint

- **Method & Path:** `POST /predict`
- **Status Endpoint:** `GET /predict/status`
- **Request Schema:** `ThermalPredictionRequest` (`backend/app/schemas.py`)
- **Response Schema:** `ThermalPredictionResponse` (`backend/app/schemas.py`)

## Request Payload (`ThermalPredictionRequest`)

```json
{
  "coordinates": [
    { "x": 0.01, "y": 0.002, "z": 0.05 },
    { "x": 0.03, "y": -0.001, "z": 0.08 }
  ],
  "time_steps": [0.0, 2.5, 5.0, 10.0],
  "inlet_temp_k": 1250.0,
  "thermal_conductivity": 28.5,
  "compute_residual": false
}
```

### Validation Rules
- `coordinates`: Non-empty list (`min_length=1`) of finite 3D `(x, y, z)` coordinates in meters.
- `time_steps`: Non-empty list (`min_length=1`) of finite simulation times in seconds (`t >= 0.0`).
- `inlet_temp_k`: Positive float (`> 0.0`, default `1250.0`).
- `thermal_conductivity`: Positive float (`> 0.0`, default `28.5`).
- `compute_residual`: Optional boolean (default `false`) to evaluate mean absolute PDE residual via `models.derivatives.compute_pde_residual`.

## Response Payload (`ThermalPredictionResponse`)

```json
{
  "model_version": "pinn-v0.1",
  "num_coordinates": 2,
  "time_steps": [0.0, 2.5, 5.0, 10.0],
  "fields": [
    {
      "t": 0.0,
      "temperatures_k": [642.15, 718.42],
      "min_temp_k": 642.15,
      "max_temp_k": 718.42
    }
  ],
  "inference_time_ms": 4.21,
  "pde_residual": null
}
```

### Alignment Guarantee
- `len(fields) == len(time_steps)` (ordered identically to `request.time_steps`).
- For every `field` in `fields`, `len(field.temperatures_k) == len(request.coordinates)` (index `i` corresponds to `request.coordinates[i]`).

## Error Responses

- `422 Unprocessable Entity` (`ValidationError`): Non-finite coordinates, empty `coordinates` or `time_steps`, or negative `time_steps`.
- `503 Service Unavailable` (`ModelNotReadyError`): PINN inference engine is not initialized or checkpoint failed to load.
