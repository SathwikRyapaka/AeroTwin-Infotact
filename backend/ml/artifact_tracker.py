"""Model artifact storage convention and tracking helper for AeroTwin."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import torch

_DEFAULT_ARTIFACTS_ROOT = Path(__file__).resolve().parents[2] / "results"


class ArtifactTracker:
    """Manages standardized storage under `checkpoints/` and `metrics/`."""

    def __init__(self, base_dir: Optional[Union[str, Path]] = None):
        env_dir = os.getenv("AEROTWIN_ARTIFACTS_DIR")
        root = Path(base_dir) if base_dir is not None else (
            Path(env_dir) if env_dir else _DEFAULT_ARTIFACTS_ROOT
        )
        self.base_dir = root
        self.checkpoints_dir = self.base_dir / "checkpoints"
        self.metrics_dir = self.base_dir / "metrics"
        self.manifest_path = self.metrics_dir / "manifest.json"

        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_run_id(model_name: str = "pinn", tag: Optional[str] = None) -> str:
        """Create a standardized timestamped run identifier."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        clean_name = model_name.strip().replace(" ", "_")
        if tag:
            clean_tag = tag.strip().replace(" ", "_")
            return f"{clean_name}_{clean_tag}_{stamp}"
        return f"{clean_name}_{stamp}"

    def checkpoint_path(self, run_id: str) -> Path:
        """Return canonical checkpoint file path inside checkpoints/."""
        return self.checkpoints_dir / f"{run_id}.pt"

    def metrics_path(self, run_id: str) -> Path:
        """Return canonical metrics JSON path inside metrics/."""
        return self.metrics_dir / f"{run_id}_metrics.json"

    def save_checkpoint(
        self,
        run_id: str,
        model_state_dict: Dict[str, Any],
        hyperparameters: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Persist a PyTorch model checkpoint and update the artifact manifest."""
        ckpt_file = self.checkpoint_path(run_id)
        payload = {
            "run_id": run_id,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "hyperparameters": hyperparameters or {},
            "metadata": metadata or {},
            "model_state_dict": model_state_dict,
        }
        torch.save(payload, ckpt_file)
        self._update_manifest(run_id, checkpoint=str(ckpt_file))
        return ckpt_file

    def log_metrics(
        self,
        run_id: str,
        metrics: Dict[str, Any],
        hyperparameters: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Persist evaluation/training metrics JSON and update the artifact manifest."""
        m_file = self.metrics_path(run_id)
        record = {
            "run_id": run_id,
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
            "hyperparameters": hyperparameters or {},
        }
        with m_file.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
        self._update_manifest(run_id, metrics=str(m_file), summary=metrics)
        return m_file

    def _load_manifest(self) -> Dict[str, Any]:
        if not self.manifest_path.exists():
            return {"runs": {}}
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _update_manifest(
        self,
        run_id: str,
        checkpoint: Optional[str] = None,
        metrics: Optional[str] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        manifest = self._load_manifest()
        runs = manifest.setdefault("runs", {})
        entry = runs.setdefault(
            run_id,
            {"run_id": run_id, "updated_at": datetime.now(timezone.utc).isoformat()},
        )
        entry["updated_at"] = datetime.now(timezone.utc).isoformat()
        if checkpoint is not None:
            entry["checkpoint"] = checkpoint
        if metrics is not None:
            entry["metrics"] = metrics
        if summary is not None:
            entry["summary"] = summary

        with self.manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)

    def list_runs(self) -> List[Dict[str, Any]]:
        """List all tracked runs ordered by most recently updated."""
        manifest = self._load_manifest()
        entries = list(manifest.get("runs", {}).values())
        entries.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
        return entries

    def get_latest_checkpoint(self, prefix: Optional[str] = None) -> Optional[Path]:
        """Return the most recent existing checkpoint path, optionally filtered by prefix."""
        for entry in self.list_runs():
            if prefix and not entry["run_id"].startswith(prefix):
                continue
            ckpt = entry.get("checkpoint")
            if ckpt and Path(ckpt).exists():
                return Path(ckpt)
        return None
