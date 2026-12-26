"""Backend ML service wrapper for AeroTwin PINN inference and checkpoint management."""

from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Union
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.derivatives import compute_pde_residual  # noqa: E402
from models.pinn_model import PINN  # noqa: E402
from ml.config_loader import HyperparameterConfig, load_hyperparameters  # noqa: E402


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve torch.device from 'auto', 'cpu', or 'cuda'."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


class PINNService:
    """Service wrapper managing PINN lifecycle, hyperparameters, checkpoints, and inference."""

    def __init__(
        self,
        config: Optional[HyperparameterConfig] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        model_version: str = "pinn-v0.3",
    ):
        self.config = config or load_hyperparameters()
        self.device = resolve_device(self.config.device)
        self.model_version = model_version
        self.checkpoint_loaded = False

        torch.manual_seed(self.config.seed)
        self.model = PINN(
            in_features=4,
            hidden_dim=self.config.hidden_dim,
            num_hidden_layers=self.config.num_hidden_layers,
            out_features=1,
            activation=self.config.activation,
        ).to(self.device)
        self.model.eval()

        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Load model weights from a saved .pt/.pth checkpoint."""
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")

        state = torch.load(path, map_location=self.device)
        state_dict = state.get("model_state_dict", state) if isinstance(state, dict) else state
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.checkpoint_loaded = True

    def save_checkpoint(self, checkpoint_path: Union[str, Path]) -> Path:
        """Save current PINN weights and hyperparameter metadata to disk."""
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_version": self.model_version,
                "hyperparameters": self.config.model_dump(),
                "model_state_dict": self.model.state_dict(),
            },
            path,
        )
        return path

    def predict(
        self,
        coordinates: Sequence[Sequence[float]],
        time_steps: Sequence[float],
        compute_residual: bool = False,
        alpha: float = 3.1998652688307863e-06,
    ) -> Dict[str, Any]:
        """Evaluate scalar temperature predictions across (x, y, z) coordinates and time steps."""
        if not coordinates or not time_steps:
            raise ValueError("Both coordinates and time_steps must be non-empty.")

        start = time.perf_counter()
        coords_tensor = torch.tensor(coordinates, dtype=torch.float32, device=self.device)
        num_coords = coords_tensor.shape[0]

        fields: List[Dict[str, Any]] = []
        residual_acc = 0.0

        for t in time_steps:
            t_col = torch.full((num_coords, 1), float(t), dtype=torch.float32, device=self.device)
            inputs = torch.cat([coords_tensor, t_col], dim=1)
            with torch.no_grad():
                temps = self.model(inputs).squeeze(-1).cpu().tolist()

            if compute_residual:
                res = compute_pde_residual(self.model, inputs, alpha=alpha, create_graph=False)
                residual_acc += float(res.abs().mean().item())

            fields.append(
                {
                    "t": float(t),
                    "temperatures_k": [float(val) for val in temps],
                    "min_temp_k": float(min(temps)),
                    "max_temp_k": float(max(temps)),
                }
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        result: Dict[str, Any] = {
            "model_version": self.model_version,
            "num_coordinates": num_coords,
            "time_steps": [float(t) for t in time_steps],
            "fields": fields,
            "inference_time_ms": round(elapsed_ms, 3),
        }
        if compute_residual:
            result["pde_residual"] = round(residual_acc / len(time_steps), 8)
        return result

    def get_status(self) -> Dict[str, Any]:
        """Return active model metadata, device, parameter count, and hyperparameters."""
        param_count = sum(p.numel() for p in self.model.parameters())
        return {
            "model_version": self.model_version,
            "device": str(self.device),
            "parameter_count": param_count,
            "checkpoint_loaded": self.checkpoint_loaded,
            "hyperparameters": self.config.model_dump(),
        }
