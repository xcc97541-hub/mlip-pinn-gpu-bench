#!/usr/bin/env python3
"""Run 2D Semiconductor Parametric Thermal PINN suite (Soft-BC vs Hard-BC + OOD hotspot extrapolation)."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
import yaml

from phys_bench.train.train_pinn import run_pinn_benchmark_suite
from phys_bench.utils import get_device, get_hardware_info, save_json, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p3_l4_bench.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    seed = int(cfg["seed"])
    set_global_seed(seed)
    device = get_device()
    hw = get_hardware_info()
    print(f"[PINN Suite] Device: {hw['device_name']}, training Soft-BC vs Hard-BC parametric thermal PINN...")

    runs_dir = Path(cfg["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = Path(cfg["reports_dir"]) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    models, results = run_pinn_benchmark_suite(device, cfg=cfg["pinn"], seed=seed)
    for mode, m in models.items():
        torch.save(m.state_dict(), runs_dir / f"thermal_pinn_{mode}.pt")
        id_l2 = results[mode]["scenarios"]["id_center"]["rel_l2_error_pct"]
        ood_l2 = results[mode]["scenarios"]["ood_corner"]["rel_l2_error_pct"]
        bc_max = results[mode]["scenarios"]["id_center"]["boundary_max_err_k"]
        print(f"  -> PINN {mode}: ID L2={id_l2:.3f}%, OOD-Corner L2={ood_l2:.3f}%, BC Max={bc_max:.6f} K ({results[mode]['train_seconds']}s)")

    out = {"hardware": hw, "seed": seed, **results}
    out_path = metrics_dir / "pinn_suite_summary.json"
    save_json(out, out_path)
    print(f"[PINN Suite] Saved -> {out_path}")


if __name__ == "__main__":
    main()
