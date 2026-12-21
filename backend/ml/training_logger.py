"""Epoch-by-epoch training run logger outputting Data, PDE, and BC losses to CSV and JSON."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

_DEFAULT_METRICS_DIR = Path(__file__).resolve().parents[2] / "results" / "metrics"


class TrainingRunLogger:
    """Records epoch-level training losses and exports them to CSV and JSON."""

    FIELDNAMES = [
        "epoch",
        "total_loss",
        "data_loss",
        "pde_loss",
        "bc_loss",
        "ic_loss",
        "lr",
        "timestamp",
    ]

    def __init__(
        self,
        run_id: str,
        output_dir: Optional[Union[str, Path]] = None,
    ):
        self.run_id = run_id
        self.output_dir = Path(output_dir) if output_dir is not None else _DEFAULT_METRICS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / f"{run_id}_history.csv"
        self.json_path = self.output_dir / f"{run_id}_history.json"
        self.records: List[Dict[str, Any]] = []

    def log_epoch(
        self,
        epoch: int,
        total_loss: float,
        data_loss: float,
        pde_loss: float,
        bc_loss: float,
        ic_loss: float = 0.0,
        lr: float = 1e-3,
    ) -> Dict[str, Any]:
        """Append one epoch's loss metrics."""
        record = {
            "epoch": int(epoch),
            "total_loss": float(total_loss),
            "data_loss": float(data_loss),
            "pde_loss": float(pde_loss),
            "bc_loss": float(bc_loss),
            "ic_loss": float(ic_loss),
            "lr": float(lr),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.records.append(record)
        return record

    def flush(self) -> Dict[str, Path]:
        """Write all recorded epochs to CSV and JSON files."""
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES)
            writer.writeheader()
            writer.writerows(self.records)

        payload = {
            "run_id": self.run_id,
            "num_epochs": len(self.records),
            "history": self.records,
        }
        with self.json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        return {"csv": self.csv_path, "json": self.json_path}
