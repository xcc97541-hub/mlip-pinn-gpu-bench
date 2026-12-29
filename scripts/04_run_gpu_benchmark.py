#!/usr/bin/env python3
"""Run synchronized CUDA FP32 / BF16 / torch.compile latency, throughput, VRAM, and drift benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
import yaml

from phys_bench.bench.gpu_bench import benchmark_mlip_inference, benchmark_pinn_inference
from phys_bench.data.md17 import download_md17, load_md17_splits
from phys_bench.models.mlip import EquivariantMLIP
from phys_bench.models.thermal_pinn import SemiconductorThermalPINN
from phys_bench.utils import get_device, get_hardware_info, save_json, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p3_l4_bench.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    set_global_seed(int(cfg["seed"]))
    device = get_device()
    hw = get_hardware_info()
    print(f"[GPU Bench] Hardware: {hw['device_name']} ({hw['vram_gb']} GB VRAM), BF16={hw['bf16_supported']}")

    mcfg = cfg["mlip"]
    pcfg = cfg["pinn"]
    gcfg = cfg["gpu_bench"]
    runs_dir = Path(cfg["runs_dir"])
    metrics_dir = Path(cfg["reports_dir"]) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Load sample real Aspirin conformation
    asp_path = download_md17(mcfg["target_molecule"], cfg["data_dir"])
    asp = load_md17_splits(asp_path, mcfg["target_molecule"], seed=int(cfg["seed"]))
    sample_R = asp.test_id.R[0]
    sample_z = asp.test_id.z

    # Load trained checkpoints if present, else initialized weights
    m_cons = EquivariantMLIP(
        hidden_dim=int(mcfg["hidden_dim"]),
        n_rbf=int(mcfg["n_rbf"]),
        n_interactions=int(mcfg["n_interactions"]),
        cutoff=float(mcfg["cutoff_ang"]),
        force_mode="conservative",
    )
    m_dir = EquivariantMLIP(
        hidden_dim=int(mcfg["hidden_dim"]),
        n_rbf=int(mcfg["n_rbf"]),
        n_interactions=int(mcfg["n_interactions"]),
        cutoff=float(mcfg["cutoff_ang"]),
        force_mode="direct",
    )
    cons_ckpt = runs_dir / "conservative_full.pt"
    dir_ckpt = runs_dir / "direct_full.pt"
    if cons_ckpt.exists():
        m_cons.load_state_dict(torch.load(cons_ckpt, map_location="cpu", weights_only=True))
        print(f"  -> Loaded trained checkpoint: {cons_ckpt}")
    if dir_ckpt.exists():
        m_dir.load_state_dict(torch.load(dir_ckpt, map_location="cpu", weights_only=True))
        print(f"  -> Loaded trained checkpoint: {dir_ckpt}")

    pinn = SemiconductorThermalPINN(
        hidden_dim=int(pcfg["hidden_dim"]),
        n_layers=int(pcfg["n_layers"]),
        bc_mode="hard",
    )
    pinn_ckpt = runs_dir / "thermal_pinn_hard.pt"
    if pinn_ckpt.exists():
        pinn.load_state_dict(torch.load(pinn_ckpt, map_location="cpu", weights_only=True))
        print(f"  -> Loaded trained checkpoint: {pinn_ckpt}")

    print("\n[GPU Bench] Running MLIP Conservative & Direct-Force inference matrix...")
    mlip_bench = benchmark_mlip_inference(
        m_cons,
        m_dir,
        sample_R,
        sample_z,
        device,
        batch_sizes=list(gcfg["batch_sizes"]),
        warmup_iters=int(gcfg["warmup_iters"]),
        bench_iters=int(gcfg["bench_iters"]),
    )

    print("[GPU Bench] Running Thermal PINN Forward & 2nd-Order Laplacian inference matrix...")
    pinn_bench = benchmark_pinn_inference(
        pinn,
        device,
        batch_sizes=list(gcfg["pinn_batch_sizes"]),
        warmup_iters=int(gcfg["warmup_iters"]),
        bench_iters=int(gcfg["bench_iters"]),
    )

    out = {"hardware": hw, "mlip": mlip_bench, "pinn": pinn_bench}
    out_path = metrics_dir / "gpu_bench_summary.json"
    save_json(out, out_path)
    print(f"[GPU Bench] Saved -> {out_path}")


if __name__ == "__main__":
    main()
