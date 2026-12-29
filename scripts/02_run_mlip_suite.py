#!/usr/bin/env python3
"""Run P3 MLIP training, transfer fine-tuning, physical conservation audit, NVE MD, and OOD diagnosis."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import torch
import yaml

from phys_bench.data.md17 import download_md17, load_md17_splits
from phys_bench.models.mlip import EquivariantMLIP
from phys_bench.physics.conservation import audit_physics_conservation, run_nve_verlet_md
from phys_bench.physics.ood import run_ood_extrapolation_diagnosis
from phys_bench.train.train_mlip import load_pretrained_backbone, train_mlip_model
from phys_bench.utils import get_device, get_hardware_info, save_json, set_global_seed


def _build_model(mcfg: dict, force_mode: str) -> EquivariantMLIP:
    return EquivariantMLIP(
        hidden_dim=int(mcfg["hidden_dim"]),
        n_rbf=int(mcfg["n_rbf"]),
        n_interactions=int(mcfg["n_interactions"]),
        cutoff=float(mcfg["cutoff_ang"]),
        force_mode=force_mode,  # type: ignore[arg-type]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p3_l4_bench.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    seed = int(cfg["seed"])
    set_global_seed(seed)
    device = get_device()
    hw = get_hardware_info()
    print(f"[MLIP Suite] Device: {hw['device_name']} ({hw['vram_gb']} GB VRAM), PyTorch {hw['torch_version']}")

    mcfg = cfg["mlip"]
    runs_dir = Path(cfg["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = Path(cfg["reports_dir"]) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()

    # Load real MD17 DFT datasets
    uracil_path = download_md17(mcfg["pretrain_molecule"], cfg["data_dir"])
    aspirin_path = download_md17(mcfg["target_molecule"], cfg["data_dir"])

    uracil = load_md17_splits(
        uracil_path,
        mcfg["pretrain_molecule"],
        n_train_full=mcfg["uracil_pretrain_train"],
        n_train_low_data=200,
        n_val=mcfg["uracil_pretrain_val"],
        n_test_id=500,
        n_test_ood_mild=500,
        n_test_ood_extreme=200,
        id_quantile=mcfg["id_energy_quantile"],
        ood_mild_quantiles=tuple(mcfg["ood_mild_quantiles"]),
        ood_extreme_quantile=mcfg["ood_extreme_quantile"],
        seed=seed,
    )
    aspirin = load_md17_splits(
        aspirin_path,
        mcfg["target_molecule"],
        n_train_full=mcfg["aspirin_full_train"],
        n_train_low_data=mcfg["aspirin_low_data_train"],
        n_val=mcfg["aspirin_val"],
        n_test_id=mcfg["aspirin_test_id"],
        n_test_ood_mild=mcfg["aspirin_test_ood_mild"],
        n_test_ood_extreme=mcfg["aspirin_test_ood_extreme"],
        id_quantile=mcfg["id_energy_quantile"],
        ood_mild_quantiles=tuple(mcfg["ood_mild_quantiles"]),
        ood_extreme_quantile=mcfg["ood_extreme_quantile"],
        seed=seed,
    )

    # 1. Pretrain conservative backbone on real DFT Uracil (3,000 frames)
    print("\n[1/6] Pretraining Conservative EquivariantMLIP on MD17 Uracil (3,000 DFT frames)...")
    set_global_seed(seed)
    m_uracil, h_uracil = train_mlip_model(
        _build_model(mcfg, "conservative"),
        uracil.train_full,
        uracil.val,
        device,
        epochs=int(mcfg["epochs_pretrain"]),
        batch_size=int(mcfg["batch_size"]),
        lr=float(mcfg["lr_pretrain"]),
        weight_decay=float(mcfg["weight_decay"]),
        energy_weight=float(mcfg["energy_weight"]),
        force_weight=float(mcfg["force_weight"]),
        grad_clip_norm=float(mcfg["grad_clip_norm"]),
        seed=seed,
        label="uracil_pretrain",
    )
    torch.save(m_uracil.state_dict(), runs_dir / "uracil_pretrain.pt")
    print(f"  -> Uracil val: E={h_uracil['best_val']['energy_mae_mev']:.2f} meV, F={h_uracil['best_val']['force_mae_mev_ang']:.2f} meV/A ({h_uracil['train_seconds']}s)")

    # Lowest-energy ID frame of Aspirin as clean starting geometry for NVE MD
    eq_idx = int(torch.argmin(aspirin.test_id.E).item())
    r0_nve = aspirin.test_id.R[eq_idx]
    z_asp = aspirin.test_id.z

    def _eval_full(model: EquivariantMLIP, hist: dict, run_nve: bool = True) -> dict:
        ood = run_ood_extrapolation_diagnosis(
            model, aspirin, device, bond_stretch_factors=list(mcfg["bond_stretch_factors"])
        )
        cons = audit_physics_conservation(
            model,
            aspirin.test_id,
            device,
            fd_eps_ang=float(mcfg["fd_eps_ang"]),
            curl_delta_ang=float(mcfg["curl_loop_delta_ang"]),
            seed=seed,
        )
        entry = {
            "train": hist,
            "test_id": ood["regimes"]["id_p0_p80"],
            "ood": ood,
            "conservation": cons,
        }
        if run_nve:
            entry["nve_md"] = run_nve_verlet_md(
                model,
                r0_nve,
                z_asp,
                device,
                n_steps=int(mcfg["nve_steps"]),
                dt_fs=float(mcfg["nve_dt_fs"]),
                init_temp_k=float(mcfg["nve_init_temp_k"]),
                seed=seed,
            )
        return entry

    results: dict[str, dict] = {}

    # 2. Conservative Full (2,000 Aspirin DFT frames, E+F)
    print("\n[2/6] Training Conservative MLIP (Full 2,000 Aspirin DFT frames, E+F)...")
    set_global_seed(seed)
    m_cons, h_cons = train_mlip_model(
        _build_model(mcfg, "conservative"),
        aspirin.train_full,
        aspirin.val,
        device,
        epochs=int(mcfg["epochs_full"]),
        batch_size=int(mcfg["batch_size"]),
        lr=float(mcfg["lr_full"]),
        weight_decay=float(mcfg["weight_decay"]),
        energy_weight=float(mcfg["energy_weight"]),
        force_weight=float(mcfg["force_weight"]),
        grad_clip_norm=float(mcfg["grad_clip_norm"]),
        seed=seed,
        label="conservative_full",
    )
    torch.save(m_cons.state_dict(), runs_dir / "conservative_full.pt")
    results["conservative_full"] = _eval_full(m_cons, h_cons, run_nve=True)
    print(f"  -> Cons Full ID: E={results['conservative_full']['test_id']['energy_mae_mev']:.2f} meV, F={results['conservative_full']['test_id']['force_mae_mev_ang']:.2f} meV/A, NVE drift={results['conservative_full']['nve_md']['final_abs_drift_mev_per_atom']:.3f} meV/at")

    # 3. Direct-Force Head Full (2,000 Aspirin DFT frames, E+F non-conservative)
    print("\n[3/6] Training Direct-Force Non-Conservative MLIP (Full 2,000 Aspirin frames)...")
    set_global_seed(seed)
    m_dir, h_dir = train_mlip_model(
        _build_model(mcfg, "direct"),
        aspirin.train_full,
        aspirin.val,
        device,
        epochs=int(mcfg["epochs_full"]),
        batch_size=int(mcfg["batch_size"]),
        lr=float(mcfg["lr_full"]),
        weight_decay=float(mcfg["weight_decay"]),
        energy_weight=float(mcfg["energy_weight"]),
        force_weight=float(mcfg["force_weight"]),
        grad_clip_norm=float(mcfg["grad_clip_norm"]),
        seed=seed,
        label="direct_full",
    )
    torch.save(m_dir.state_dict(), runs_dir / "direct_full.pt")
    results["direct_full"] = _eval_full(m_dir, h_dir, run_nve=True)
    print(f"  -> Direct Full ID: E={results['direct_full']['test_id']['energy_mae_mev']:.2f} meV, F={results['direct_full']['test_id']['force_mae_mev_ang']:.2f} meV/A, NVE drift={results['direct_full']['nve_md']['final_abs_drift_mev_per_atom']:.3f} meV/at (exploded={results['direct_full']['nve_md']['exploded']})")

    # 4. Energy-Only Conservative Ablation (2,000 Aspirin frames, force_weight=0)
    print("\n[4/6] Training Energy-Only Conservative MLIP Ablation (force_weight=0)...")
    set_global_seed(seed)
    m_eonly, h_eonly = train_mlip_model(
        _build_model(mcfg, "conservative"),
        aspirin.train_full,
        aspirin.val,
        device,
        epochs=int(mcfg["epochs_full"]),
        batch_size=int(mcfg["batch_size"]),
        lr=float(mcfg["lr_full"]),
        weight_decay=float(mcfg["weight_decay"]),
        energy_weight=float(mcfg["energy_weight"]),
        force_weight=0.0,
        grad_clip_norm=float(mcfg["grad_clip_norm"]),
        seed=seed,
        label="energy_only_full",
    )
    torch.save(m_eonly.state_dict(), runs_dir / "energy_only_full.pt")
    results["energy_only_full"] = _eval_full(m_eonly, h_eonly, run_nve=True)
    print(f"  -> Energy-Only ID: E={results['energy_only_full']['test_id']['energy_mae_mev']:.2f} meV, F={results['energy_only_full']['test_id']['force_mae_mev_ang']:.2f} meV/A")

    # 5. Low-Data Scratch (200 Aspirin DFT frames)
    print("\n[5/6] Training Conservative MLIP From Scratch on Low-Data Aspirin (200 frames)...")
    set_global_seed(seed)
    m_scr, h_scr = train_mlip_model(
        _build_model(mcfg, "conservative"),
        aspirin.train_low_data,
        aspirin.val,
        device,
        epochs=int(mcfg["epochs_low_data"]),
        batch_size=16,
        lr=float(mcfg["lr_full"]),
        weight_decay=float(mcfg["weight_decay"]),
        energy_weight=float(mcfg["energy_weight"]),
        force_weight=float(mcfg["force_weight"]),
        grad_clip_norm=float(mcfg["grad_clip_norm"]),
        seed=seed,
        label="scratch_low200",
    )
    results["scratch_low200"] = _eval_full(m_scr, h_scr, run_nve=False)
    print(f"  -> Scratch-200 ID: E={results['scratch_low200']['test_id']['energy_mae_mev']:.2f} meV, F={results['scratch_low200']['test_id']['force_mae_mev_ang']:.2f} meV/A")

    # 6. Transfer Fine-Tuning (Uracil Pretrained -> 200 Aspirin DFT frames)
    print("\n[6/6] Fine-Tuning Uracil-Pretrained MLIP on Low-Data Aspirin (200 frames)...")
    set_global_seed(seed)
    m_ft = _build_model(mcfg, "conservative")
    n_loaded = load_pretrained_backbone(m_ft, m_uracil.state_dict())
    print(f"  -> Loaded {n_loaded} pretrained tensors from Uracil backbone.")
    m_ft, h_ft = train_mlip_model(
        m_ft,
        aspirin.train_low_data,
        aspirin.val,
        device,
        epochs=int(mcfg["epochs_low_data"]),
        batch_size=16,
        lr=float(mcfg["lr_finetune"]),
        weight_decay=float(mcfg["weight_decay"]),
        energy_weight=float(mcfg["energy_weight"]),
        force_weight=float(mcfg["force_weight"]),
        grad_clip_norm=float(mcfg["grad_clip_norm"]),
        seed=seed,
        label="finetuned_low200",
    )
    torch.save(m_ft.state_dict(), runs_dir / "finetuned_low200.pt")
    results["finetuned_low200"] = _eval_full(m_ft, h_ft, run_nve=False)
    print(f"  -> FineTuned-200 ID: E={results['finetuned_low200']['test_id']['energy_mae_mev']:.2f} meV, F={results['finetuned_low200']['test_id']['force_mae_mev_ang']:.2f} meV/A")

    summary = {
        "hardware": hw,
        "seed": seed,
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "data_audit": {"uracil": uracil.audit, "aspirin": aspirin.audit},
        "uracil_pretrain": h_uracil,
        "models": results,
    }
    out_path = metrics_dir / "mlip_suite_summary.json"
    save_json(summary, out_path)
    print(f"\n[MLIP Suite] DONE in {summary['total_wall_seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
