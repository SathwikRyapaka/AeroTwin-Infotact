from __future__ import annotations

import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "pinn_v03_final_day20"

SOURCES = {
    "forward": {
        "src_dir": ROOT / "results" / "pinn_v03_lbfgs",
        "out_pt": "forward_pinn_v03_final.pt",
        "status": "finalized_forward_lbfgs",
        "caveats": [
            "residual_norm is computed from epoch-2000 Adam history (pre-50-step L-BFGS).",
            "Material linear fits are prototype assumptions; peak validation T (~1175.5 K) exceeds ~970 K Inconel 718 service limit.",
        ],
    },
    "inverse": {
        "src_dir": ROOT / "results" / "pinn_v03_inverse_anchored",
        "out_pt": "inverse_pinn_v03_final.pt",
        "status": "finalized_inverse_lbfgs_anchored_init",
        "caveats": [
            "Initialized at true reference (k0_init=11.4, k1_init=0.016); K0 (+11.08%) and K1 (+17.66%) remain above the <5% inverse target.",
            "residual_norm is computed from epoch-2000 Adam history (pre-50-step L-BFGS).",
            "Protected baseline results/pinn_v03_full_inverse/ was left untouched.",
        ],
    },
}


def git_info() -> dict[str, object]:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ).strip()
    )
    return {"git_commit": commit, "git_dirty": dirty}


def compute_alpha(k0: float, k1: float, rho: float, cp0: float, cp1: float, temp_k: float) -> float:
    dt = temp_k - 300.0
    return (k0 + k1 * dt) / (rho * (cp0 + cp1 * dt))


def export_one(role: str, cfg: dict[str, object], repo_meta: dict[str, object]) -> dict[str, object]:
    src_dir: Path = cfg["src_dir"]  # type: ignore[assignment]
    ckpt_path = src_dir / "pinn_v03_model.pt"
    metrics_path = src_dir / "pinn_v03_metrics.json"
    hist_path = src_dir / "pinn_v03_training_history.csv"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics_json = json.load(f)
    last_row = pd.read_csv(hist_path).iloc[-1]

    mat = metrics_json["material_reference"]
    k0_true, k1_true = float(mat["K0"]), float(mat["K1"])
    rho, cp0, cp1 = float(mat["rho"]), float(mat["CP0"]), float(mat["CP1"])
    k0_hat = float(ckpt["k0_hat"])
    k1_hat = float(ckpt["k1_hat"])

    alpha_ref = compute_alpha(k0_true, k1_true, rho, cp0, cp1, 300.0)
    alpha_est = compute_alpha(k0_hat, k1_hat, rho, cp0, cp1, 300.0)
    alpha_est_700k = compute_alpha(k0_hat, k1_hat, rho, cp0, cp1, 700.0)

    pde_mse = float(last_row["pde"])
    bc_mse = float(last_row["boundary"])
    ic_mse = float(last_row["initial"])
    data_mse = float(last_row["data"])
    pde_rms = math.sqrt(pde_mse)
    combined_physics_rms = math.sqrt(pde_mse + bc_mse + ic_mse)

    metadata = {
        "day": 20,
        "role": role,
        "mode": metrics_json["mode"],
        "schema_version": metrics_json["schema_version"],
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "output_checkpoint": f"results/pinn_v03_final_day20/{cfg['out_pt']}",
        "status": cfg["status"],
        **repo_meta,
        "alpha_est": alpha_est,
        "alpha_est_units": "m^2/s (at T_ref=300 K: k0_hat / (rho * CP0))",
        "alpha_ref": alpha_ref,
        "alpha_rel_error": abs(alpha_est - alpha_ref) / alpha_ref,
        "alpha_est_700K": alpha_est_700k,
        "k0_init": float(metrics_json["k0_init"]),
        "k1_init": float(metrics_json["k1_init"]),
        "k0_hat": k0_hat,
        "k1_hat": k1_hat,
        "k0_rel_error": abs(k0_hat - k0_true) / k0_true,
        "k1_rel_error": abs(k1_hat - k1_true) / k1_true,
        "residual_norm": pde_rms,
        "residual_norm_definition": "RMS PDE residual sqrt(loss_pde) from final logged Adam epoch (epoch 2000, pre-L-BFGS)",
        "residual_breakdown": {
            "source_stage": "adam_epoch_2000_pre_lbfgs",
            "epoch": int(last_row["epoch"]),
            "pde_rms": pde_rms,
            "boundary_rms": math.sqrt(bc_mse),
            "initial_rms": math.sqrt(ic_mse),
            "data_rms": math.sqrt(data_mse),
            "combined_physics_rms": combined_physics_rms,
            "weighted_total_loss": float(last_row["total"]),
        },
        "training": {
            "epochs": int(metrics_json["epochs"]),
            "lbfgs_steps": int(metrics_json["lbfgs_steps"]),
            "lr": float(metrics_json["lr"]),
            "lr_phys": metrics_json["lr_phys"],
            "loss_weights": metrics_json["loss_weights"],
            "seed": int(metrics_json["seed"]),
        },
        "validation_overall": metrics_json["metrics"]["overall"],
        "caveats": cfg["caveats"],
    }

    enriched_ckpt = dict(ckpt)
    enriched_ckpt["alpha_est"] = alpha_est
    enriched_ckpt["residual_norm"] = pde_rms
    enriched_ckpt["day20_metadata"] = metadata

    out_pt = OUT_DIR / str(cfg["out_pt"])
    torch.save(enriched_ckpt, out_pt)
    return metadata


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    repo_meta = git_info()
    manifest = {
        role: export_one(role, cfg, repo_meta) for role, cfg in SOURCES.items()
    }
    manifest_path = OUT_DIR / "checkpoint_metadata.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Exported Day 20 checkpoints to {OUT_DIR}")
    for role, meta in manifest.items():
        print(
            f"  [{role}] alpha_est={meta['alpha_est']:.6e} m^2/s | "
            f"residual_norm={meta['residual_norm']:.6f} | "
            f"MAE={meta['validation_overall']['MAE_K']:.2f} K | "
            f"Rel_L2={meta['validation_overall']['Relative_L2']:.4f}"
        )


if __name__ == "__main__":
    main()
