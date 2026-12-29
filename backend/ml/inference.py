"""Inference wrapper for AeroTwin dataset v0.3 PINN checkpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from models.pinn_model import PINN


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
        strict_load: bool = True,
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

    @staticmethod
    def _parse_scaling(scale_cfg: Mapping[str, Any], default: V03Scaling) -> V03Scaling:
        length_ref_m = float(scale_cfg.get("L_ref_m", default.length_ref_m))
        time_ref_s = float(scale_cfg.get("t_ref_s", default.time_ref_s))

        if "T_offset_K" in scale_cfg:
            temp_offset_k = float(scale_cfg["T_offset_K"])
        elif "T_offset_k" in scale_cfg:
            temp_offset_k = float(scale_cfg["T_offset_k"])
        else:
            temp_offset_k = default.temp_offset_k

        if "T_ref_K" in scale_cfg:
            temp_scale_k = float(scale_cfg["T_ref_K"])
        elif "T_scale_k" in scale_cfg:
            temp_scale_k = float(scale_cfg["T_scale_k"])
        else:
            temp_scale_k = default.temp_scale_k

        for name, val in (
            ("L_ref_m", length_ref_m),
            ("t_ref_s", time_ref_s),
            ("T_ref_K", temp_scale_k),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Invalid scaling value {name}={val}; must be finite and > 0.")
        if not math.isfinite(temp_offset_k):
            raise ValueError(f"Invalid scaling value T_offset_K={temp_offset_k}; must be finite.")

        return V03Scaling(
            length_ref_m=length_ref_m,
            time_ref_s=time_ref_s,
            temp_offset_k=temp_offset_k,
            temp_scale_k=temp_scale_k,
        )

    def _build_model_from_metadata(self, state_dict: Mapping[str, Any]) -> nn.Module:
        model_cfg = self.metadata.get("model_config")
        if isinstance(model_cfg, Mapping):
            return PINN(
                in_features=int(model_cfg.get("in_features", 4)),
                hidden_dim=int(model_cfg.get("hidden_dim", 128)),
                num_hidden_layers=int(
                    model_cfg.get("num_hidden_layers", model_cfg.get("num_layers", 4))
                ),
                out_features=int(model_cfg.get("out_features", 1)),
                activation=str(model_cfg.get("activation", "tanh")),
            )

        arch = self.metadata.get("arch")
        if isinstance(arch, Mapping):
            return ResidualMLP(
                in_features=int(arch.get("in_features", 4)),
                out_features=int(arch.get("out_features", 1)),
                hidden_dim=int(arch.get("hidden_dim", 128)),
                num_layers=int(arch.get("num_layers", arch.get("num_hidden_layers", 4))),
            )

        sd_keys = list(state_dict.keys())
        if any(str(k).startswith("network.") for k in sd_keys):
            raise ValueError(
                "Checkpoint contains 'network.*' weights but is missing 'model_config' metadata "
                "required to reconstruct models.pinn_model.PINN."
            )

        return ResidualMLP()

    def _load_model(self, model: nn.Module | None, strict_load: bool) -> nn.Module:
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        if not isinstance(payload, Mapping):
            raise ValueError(
                f"Expected checkpoint mapping at {self.checkpoint_path}, got {type(payload).__name__}."
            )

        self.metadata = {
            k: v
            for k, v in payload.items()
            if k not in {"model_state_dict", "state_dict", "optimizer_state_dict"}
        }

        if "model_state_dict" in payload and payload["model_state_dict"] is not None:
            state_dict = payload["model_state_dict"]
        elif "state_dict" in payload and payload["state_dict"] is not None:
            state_dict = payload["state_dict"]
        else:
            if all(isinstance(v, torch.Tensor) for v in payload.values()) and len(payload) > 0:
                state_dict = payload
            else:
                raise ValueError(
                    f"Checkpoint {self.checkpoint_path} does not contain a valid "
                    "'model_state_dict' or 'state_dict'."
                )

        if not isinstance(state_dict, Mapping) or len(state_dict) == 0:
            raise ValueError(f"Checkpoint {self.checkpoint_path} contains an empty or invalid state_dict.")

        scale_cfg = self.metadata.get("scaling")
        if isinstance(scale_cfg, Mapping):
            self.scaling = self._parse_scaling(scale_cfg, self.scaling)

        if model is None:
            model = self._build_model_from_metadata(state_dict)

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

        # Check actual v0.3 training keys first, then legacy aliases.
        for key in ("k0_hat", "K0", "k0_est"):
            if key in self.metadata and self.metadata[key] is not None:
                params["K0"] = float(self.metadata[key])
                break
        for key in ("k1_hat", "K1", "k1_est"):
            if key in self.metadata and self.metadata[key] is not None:
                params["K1"] = float(self.metadata[key])
                break

        phys_sd = self.metadata.get("physics_state_dict")
        if isinstance(phys_sd, Mapping):
            if (
                params["K0"] is None
                and "k0_init" in phys_sd
                and "log_k0_ratio" in phys_sd
            ):
                k0_val = float(phys_sd["k0_init"]) * math.exp(float(phys_sd["log_k0_ratio"]))
                params["K0"] = k0_val
            if (
                params["K1"] is None
                and "k1_init" in phys_sd
                and "log_k1_ratio" in phys_sd
            ):
                k1_val = float(phys_sd["k1_init"]) * math.exp(float(phys_sd["log_k1_ratio"]))
                params["K1"] = k1_val

        return params
