"""Inference wrapper for AeroTwin dataset v0.3 PINN checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class V03Scaling:
    """Reference scales for AeroTwin dataset v0.3."""

    length_ref_m: float = 0.01
    time_ref_s: float = 10.0
    temp_offset_k: float = 300.0
    temp_scale_k: float = 1000.0


class ResidualMLP(nn.Module):
    """Fallback MLP matching standard 4D (x*, y*, z*, t*) -> T* PINN checkpoints."""

    def __init__(
        self,
        in_features: int = 4,
        out_features: int = 1,
        hidden_dim: int = 128,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_features, hidden_dim), nn.Tanh()]
        for _ in range(max(0, num_layers - 1)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PINNPredictor:
    """Loads a v0.3 PINN checkpoint in eval mode and predicts temperature in Kelvin."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        model: nn.Module | None = None,
        device: str | torch.device | None = None,
        scaling: V03Scaling = V03Scaling(),
        strict_load: bool = False,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.scaling = scaling
        self.metadata: dict[str, Any] = {}
        self.model = self._load_model(model=model, strict_load=strict_load)
        self.model.eval()

    def _load_model(self, model: nn.Module | None, strict_load: bool) -> nn.Module:
        payload = torch.load(self.checkpoint_path, map_location=self.device)

        if isinstance(payload, dict):
            self.metadata = {
                k: v
                for k, v in payload.items()
                if k not in {"model_state_dict", "state_dict", "optimizer_state_dict"}
            }
            state_dict = (
                payload.get("model_state_dict")
                or payload.get("state_dict")
                or payload
            )
        else:
            state_dict = payload

        scale_cfg = self.metadata.get("scaling") if isinstance(self.metadata, dict) else None
        if isinstance(scale_cfg, dict):
            self.scaling = V03Scaling(
                length_ref_m=float(scale_cfg.get("L_ref_m", self.scaling.length_ref_m)),
                time_ref_s=float(scale_cfg.get("t_ref_s", self.scaling.time_ref_s)),
                temp_offset_k=float(scale_cfg.get("T_offset_k", self.scaling.temp_offset_k)),
                temp_scale_k=float(scale_cfg.get("T_scale_k", self.scaling.temp_scale_k)),
            )

        if model is None:
            arch = self.metadata.get("arch", {}) if isinstance(self.metadata, dict) else {}
            model = ResidualMLP(
                in_features=int(arch.get("in_features", 4)),
                out_features=int(arch.get("out_features", 1)),
                hidden_dim=int(arch.get("hidden_dim", 128)),
                num_layers=int(arch.get("num_layers", 4)),
            )

        model = model.to(self.device)
        model.load_state_dict(state_dict, strict=strict_load)
        return model

    def _to_inputs_tensor(
        self,
        coords: np.ndarray | Sequence[Sequence[float]] | torch.Tensor,
        t: np.ndarray | Sequence[float] | float | torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(coords, torch.Tensor):
            coords_t = coords.detach()
            if coords_t.ndim == 1:
                if coords_t.shape[0] != 3:
                    raise ValueError(f"Expected 1D coords of shape (3,), got {tuple(coords_t.shape)}")
                coords_t = coords_t.reshape(1, 3)
            elif coords_t.ndim != 2 or coords_t.shape[1] != 3:
                raise ValueError(f"Expected coords of shape (N, 3), got {tuple(coords_t.shape)}")
            coords_t = coords_t.to(device=self.device, dtype=torch.float32)
        else:
            coords_arr = np.asarray(coords, dtype=np.float32)
            if coords_arr.ndim == 1:
                if coords_arr.shape[0] != 3:
                    raise ValueError(f"Expected 1D coords of shape (3,), got {coords_arr.shape}")
                coords_arr = coords_arr.reshape(1, 3)
            elif coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
                raise ValueError(f"Expected coords of shape (N, 3), got {coords_arr.shape}")
            coords_t = torch.from_numpy(np.ascontiguousarray(coords_arr)).to(self.device)

        n_points = coords_t.shape[0]

        if isinstance(t, torch.Tensor):
            t_t = t.detach()
            if t_t.ndim == 0:
                t_t = t_t.to(device=self.device, dtype=torch.float32).expand(n_points, 1)
            elif t_t.ndim == 1:
                if t_t.shape[0] != n_points:
                    raise ValueError(
                        f"Time length ({t_t.shape[0]}) does not match coords rows ({n_points})"
                    )
                t_t = t_t.to(device=self.device, dtype=torch.float32).reshape(n_points, 1)
            elif t_t.ndim == 2 and t_t.shape == (n_points, 1):
                t_t = t_t.to(device=self.device, dtype=torch.float32)
            else:
                raise ValueError(f"Expected t scalar, (N,), or (N, 1), got {tuple(t_t.shape)}")
        else:
            t_arr = np.asarray(t, dtype=np.float32)
            if t_arr.ndim == 0:
                t_t = torch.full((n_points, 1), float(t_arr), device=self.device, dtype=torch.float32)
            elif t_arr.ndim == 1:
                if t_arr.shape[0] != n_points:
                    raise ValueError(
                        f"Time length ({t_arr.shape[0]}) does not match coords rows ({n_points})"
                    )
                t_t = torch.from_numpy(np.ascontiguousarray(t_arr.reshape(n_points, 1))).to(self.device)
            elif t_arr.ndim == 2 and t_arr.shape == (n_points, 1):
                t_t = torch.from_numpy(np.ascontiguousarray(t_arr)).to(self.device)
            else:
                raise ValueError(f"Expected t scalar, (N,), or (N, 1), got {t_arr.shape}")

        if not (torch.isfinite(coords_t).all() and torch.isfinite(t_t).all()):
            raise ValueError("Input coords or t contains NaN or inf values.")

        x_star = coords_t / self.scaling.length_ref_m
        t_star = t_t / self.scaling.time_ref_s
        return torch.cat([x_star, t_star], dim=1)

    def predict(
        self,
        coords: np.ndarray | Sequence[Sequence[float]] | torch.Tensor,
        t: np.ndarray | Sequence[float] | float | torch.Tensor,
        *,
        return_torch: bool = False,
        batch_size: int | None = None,
    ) -> np.ndarray | torch.Tensor:
        """Predict temperature in Kelvin for physical coords (m) and time t (s)."""
        inputs = self._to_inputs_tensor(coords, t)
        n_total = inputs.shape[0]
        step = n_total if batch_size is None or batch_size <= 0 else batch_size

        out_device = self.device if return_torch else torch.device("cpu")
        out_k = torch.empty((n_total,), device=out_device, dtype=torch.float32)

        scale_k = float(self.scaling.temp_scale_k)
        offset_k = float(self.scaling.temp_offset_k)

        with torch.inference_mode():
            for start in range(0, n_total, step):
                end = min(start + step, n_total)
                batch = inputs[start:end]

                pred_star = self.model(batch)
                if isinstance(pred_star, (tuple, list)):
                    pred_star = pred_star[0]
                if pred_star.ndim == 2 and pred_star.shape[1] == 1:
                    pred_star = pred_star.squeeze(1)

                temp_k = pred_star * scale_k + offset_k
                if not torch.isfinite(temp_k).all():
                    raise FloatingPointError("Model produced NaN or inf temperature predictions.")

                out_k[start:end] = temp_k.to(device=out_device, dtype=torch.float32)

        return out_k if return_torch else out_k.numpy()

    def learned_params(self) -> dict[str, float | None]:
        """Return (K0, K1) metadata if present in the checkpoint."""
        params: dict[str, float | None] = {"K0": None, "K1": None}
        for key in ("K0", "K1", "k0_est", "k1_est"):
            if key in self.metadata and self.metadata[key] is not None:
                norm_key = "K0" if key.lower().startswith("k0") else "K1"
                params[norm_key] = float(self.metadata[key])
        return params
