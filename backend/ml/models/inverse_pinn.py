"""Inverse PINN wrapper combining the baseline MLP with learnable v0.3 conductivity.

This module provides the Day 16 inverse architecture without duplicating
``models.pinn_model.PINN`` or ``models.losses_v03.ConductivityParameters``.
For AeroTwin dataset v0.3, the thermal conductivity follows
``k(T) = K0 + K1 * (T - 300)`` with reference values ``K0 = 11.4`` and
``K1 = 0.016``; both parameters are parameterized in log-ratio space as
trainable ``nn.Parameter`` scalars (or fixed buffers when frozen) so they
stay strictly positive across PDE and Robin boundary residuals.
"""

from __future__ import annotations

import math
import numbers
from typing import Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn

from models.losses_v03 import ConductivityParameters
from models.pinn_model import PINN

DEFAULT_K0_INIT = 11.4
DEFAULT_K1_INIT = 0.016


def _validate_positive_lr(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return fval


class InversePINN(nn.Module):
    """PINN with learnable positivity-preserving conductivity parameters (K0, K1).

    ``forward(inputs)`` returns only the nondimensional temperature prediction
    ``T*`` with shape ``(N, out_features)`` so the module stays directly
    compatible with ``compute_composite_loss_v03`` and existing inference helpers.
    """

    def __init__(
        self,
        in_features: int = 4,
        hidden_dim: int = 128,
        num_hidden_layers: int = 4,
        out_features: int = 1,
        activation: str = "tanh",
        k0_init: float = DEFAULT_K0_INIT,
        k1_init: float = DEFAULT_K1_INIT,
        trainable_k0: bool = True,
        trainable_k1: bool = True,
    ) -> None:
        super().__init__()
        self.model_config: Dict[str, object] = {
            "in_features": int(in_features),
            "hidden_dim": int(hidden_dim),
            "num_hidden_layers": int(num_hidden_layers),
            "out_features": int(out_features),
            "activation": str(activation),
        }
        self.model = PINN(
            in_features=int(in_features),
            hidden_dim=int(hidden_dim),
            num_hidden_layers=int(num_hidden_layers),
            out_features=int(out_features),
            activation=str(activation),
        )
        self.physics_params = ConductivityParameters(
            k0_init=k0_init,
            k1_init=k1_init,
            trainable_k0=trainable_k0,
            trainable_k1=trainable_k1,
        )

    @property
    def k0(self) -> torch.Tensor:
        return self.physics_params.k0

    @property
    def k1(self) -> torch.Tensor:
        return self.physics_params.k1

    def get_conductivity(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return strictly positive ``(K0, K1)`` tensors attached to autograd."""
        return self.physics_params()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)

    def network_parameters(self) -> List[nn.Parameter]:
        """Return trainable neural network parameters only."""
        return [p for p in self.model.parameters() if p.requires_grad]

    def physics_parameters(self) -> List[nn.Parameter]:
        """Return trainable conductivity parameters (``log_k0_ratio``, ``log_k1_ratio``)."""
        return [p for p in self.physics_params.parameters() if p.requires_grad]

    def parameter_groups(
        self,
        lr: float = 1e-3,
        lr_phys: Optional[float] = 1e-2,
    ) -> List[Dict[str, object]]:
        """Build disjoint optimizer parameter groups for network and physics params."""
        net_lr = _validate_positive_lr("lr", lr)
        groups: List[Dict[str, object]] = []

        net_params = self.network_parameters()
        if net_params:
            groups.append({"params": net_params, "lr": net_lr})

        phys_params = self.physics_parameters()
        if phys_params:
            if lr_phys is None:
                raise ValueError("lr_phys must be provided when physics parameters are trainable.")
            groups.append({"params": phys_params, "lr": _validate_positive_lr("lr_phys", lr_phys)})
        elif lr_phys is not None:
            _validate_positive_lr("lr_phys", lr_phys)

        return groups

    def conductivity_summary(self) -> Dict[str, object]:
        """Return a JSON-serializable snapshot of the conductivity state."""
        return {
            "K0": float(self.k0.detach().item()),
            "K1": float(self.k1.detach().item()),
            "k0_init": float(self.physics_params.k0_init.detach().item()),
            "k1_init": float(self.physics_params.k1_init.detach().item()),
            "log_k0_ratio": float(self.physics_params.log_k0_ratio.detach().item()),
            "log_k1_ratio": float(self.physics_params.log_k1_ratio.detach().item()),
            "trainable_k0": self.physics_params.trainable_k0,
            "trainable_k1": self.physics_params.trainable_k1,
        }

    @classmethod
    def from_checkpoint_dict(
        cls,
        checkpoint: Mapping[str, object],
        *,
        trainable_k0: Optional[bool] = None,
        trainable_k1: Optional[bool] = None,
    ) -> "InversePINN":
        """Instantiate from a ``pinn-v0.3`` checkpoint dictionary."""
        if not isinstance(checkpoint, Mapping):
            raise TypeError("checkpoint must be a mapping.")
        if "model_state_dict" not in checkpoint or "model_config" not in checkpoint:
            raise ValueError("checkpoint must contain 'model_state_dict' and 'model_config'.")

        cfg = checkpoint["model_config"]
        if not isinstance(cfg, Mapping):
            raise TypeError("checkpoint['model_config'] must be a mapping.")

        is_inverse = checkpoint.get("mode") == "inverse"
        instance = cls(
            in_features=int(cfg.get("in_features", 4)),
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            num_hidden_layers=int(cfg.get("num_hidden_layers", 4)),
            out_features=int(cfg.get("out_features", 1)),
            activation=str(cfg.get("activation", "tanh")),
            k0_init=float(checkpoint.get("k0_init", DEFAULT_K0_INIT)),
            k1_init=float(checkpoint.get("k1_init", DEFAULT_K1_INIT)),
            trainable_k0=is_inverse if trainable_k0 is None else bool(trainable_k0),
            trainable_k1=is_inverse if trainable_k1 is None else bool(trainable_k1),
        )
        instance.model.load_state_dict(checkpoint["model_state_dict"])

        phys_sd = checkpoint.get("physics_state_dict")
        if phys_sd is not None:
            instance.physics_params.load_state_dict(phys_sd)

        return instance
