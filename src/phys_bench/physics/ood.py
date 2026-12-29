"""In-distribution vs OOD energy-tail evaluation, force-magnitude calibration, and bond-stretch stress."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from phys_bench.data.md17 import MD17Dataset, MD17SplitBundle
from phys_bench.models.mlip import EquivariantMLIP


def evaluate_mlip_split(
    model: EquivariantMLIP,
    dataset: MD17Dataset,
    device: torch.device,
    *,
    batch_size: int = 64,
    collect_force_arrays: bool = False,
) -> dict[str, Any]:
    """Evaluate Energy & Force MAE/RMSE and force direction cosine similarity on a split."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    e_preds: list[np.ndarray] = []
    e_trues: list[np.ndarray] = []
    f_preds: list[np.ndarray] = []
    f_trues: list[np.ndarray] = []

    for batch in loader:
        R = batch["R"].to(device)
        E_true = batch["E"].to(device)
        F_true = batch["F"].to(device)
        z = batch["z"][0].to(device)

        E_pred, F_pred = model(R, z, compute_forces=True, create_graph=False)
        assert F_pred is not None
        e_preds.append(E_pred.detach().cpu().numpy())
        e_trues.append(E_true.detach().cpu().numpy())
        f_preds.append(F_pred.detach().cpu().numpy())
        f_trues.append(F_true.detach().cpu().numpy())

    ep = np.concatenate(e_preds, axis=0)
    et = np.concatenate(e_trues, axis=0)
    fp = np.concatenate(f_preds, axis=0)  # (M, N, 3)
    ft = np.concatenate(f_trues, axis=0)

    e_err_mev = np.abs(ep - et) * 1000.0
    f_err_mev = np.abs(fp - ft) * 1000.0

    # Per-atom force cosine similarity
    fp_flat = fp.reshape(-1, 3)
    ft_flat = ft.reshape(-1, 3)
    denom = np.linalg.norm(fp_flat, axis=-1) * np.linalg.norm(ft_flat, axis=-1) + 1e-12
    cos_sim = np.sum(fp_flat * ft_flat, axis=-1) / denom

    out: dict[str, Any] = {
        "n_frames": int(len(et)),
        "energy_mae_mev": round(float(np.mean(e_err_mev)), 3),
        "energy_rmse_mev": round(float(np.sqrt(np.mean(e_err_mev**2))), 3),
        "energy_mae_mev_per_atom": round(float(np.mean(e_err_mev) / fp.shape[1]), 4),
        "force_mae_mev_ang": round(float(np.mean(f_err_mev)), 3),
        "force_rmse_mev_ang": round(float(np.sqrt(np.mean(f_err_mev**2))), 3),
        "force_max_err_mev_ang": round(float(np.max(f_err_mev)), 2),
        "force_cos_sim_mean": round(float(np.mean(cos_sim)), 5),
    }
    if collect_force_arrays:
        out["_fp"] = fp_flat
        out["_ft"] = ft_flat
    return out


def run_ood_extrapolation_diagnosis(
    model: EquivariantMLIP,
    bundle: MD17SplitBundle,
    device: torch.device,
    *,
    bond_stretch_factors: list[float] | None = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Quantify ID vs OOD-Mild (P80-P95) vs OOD-Extreme (>P99) degradation, force-bin bias, and bond stretch."""
    factors = bond_stretch_factors or [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.35]

    id_res = evaluate_mlip_split(model, bundle.test_id, device, batch_size=batch_size, collect_force_arrays=True)
    mild_res = evaluate_mlip_split(model, bundle.test_ood_mild, device, batch_size=batch_size, collect_force_arrays=True)
    ext_res = evaluate_mlip_split(model, bundle.test_ood_extreme, device, batch_size=batch_size, collect_force_arrays=True)

    # Combine all test force norms to measure error growth vs true force magnitude |F_DFT|
    fp_all = np.concatenate([id_res.pop("_fp"), mild_res.pop("_fp"), ext_res.pop("_fp")], axis=0)
    ft_all = np.concatenate([id_res.pop("_ft"), mild_res.pop("_ft"), ext_res.pop("_ft")], axis=0)

    true_norm = np.linalg.norm(ft_all, axis=-1)
    pred_norm = np.linalg.norm(fp_all, axis=-1)
    vec_err_mev = np.linalg.norm(fp_all - ft_all, axis=-1) * 1000.0

    bin_edges = [0.0, 0.5, 1.0, 1.5, 2.5, 4.0, 100.0]
    bin_labels = ["0.0-0.5", "0.5-1.0", "1.0-1.5", "1.5-2.5", "2.5-4.0", ">4.0"]
    force_bins: list[dict[str, Any]] = []
    for lo, hi, lbl in zip(bin_edges[:-1], bin_edges[1:], bin_labels):
        mask = (true_norm >= lo) & (true_norm < hi)
        if not np.any(mask):
            continue
        force_bins.append(
            {
                "bin_ev_ang": lbl,
                "count": int(np.sum(mask)),
                "true_norm_mean_ev_ang": round(float(np.mean(true_norm[mask])), 4),
                "pred_norm_mean_ev_ang": round(float(np.mean(pred_norm[mask])), 4),
                "force_vec_mae_mev_ang": round(float(np.mean(vec_err_mev[mask])), 2),
                "norm_bias_mev_ang": round(float(np.mean(pred_norm[mask] - true_norm[mask]) * 1000.0), 2),
            }
        )

    # Radial bond-stretch extrapolation curve around lowest-energy ID frame
    eq_idx = int(torch.argmin(bundle.test_id.E).item())
    R_eq = bundle.test_id.R[eq_idx].to(device)  # (N, 3)
    com = R_eq.mean(dim=0, keepdim=True)
    R_centered = R_eq - com
    z = bundle.test_id.z.to(device)

    model.eval()
    stretch_rows: list[dict[str, Any]] = []
    e_at_1: float | None = None
    for alpha in factors:
        R_scaled = (R_centered * float(alpha) + com).unsqueeze(0)
        E_s, F_s = model(R_scaled, z, compute_forces=True, create_graph=False)
        assert F_s is not None
        e_val = float(E_s[0].item())
        if abs(alpha - 1.0) < 1e-6:
            e_at_1 = e_val
        # Radial projection of force along outward vector (negative = restoring inward, positive = repulsive outward)
        r_vec = R_centered.detach().cpu().numpy()
        r_norm = np.linalg.norm(r_vec, axis=-1, keepdims=True) + 1e-9
        f_np = F_s[0].detach().cpu().numpy()
        radial_force = float(np.mean(np.sum(f_np * (r_vec / r_norm), axis=-1)))
        stretch_rows.append(
            {
                "scale_factor": float(alpha),
                "energy_ev": round(e_val, 5),
                "mean_force_norm_ev_ang": round(float(np.mean(np.linalg.norm(f_np, axis=-1))), 4),
                "mean_radial_force_ev_ang": round(radial_force, 4),
            }
        )

    if e_at_1 is not None:
        for row in stretch_rows:
            row["delta_energy_ev"] = round(row["energy_ev"] - e_at_1, 5)

    return {
        "regimes": {
            "id_p0_p80": id_res,
            "ood_mild_p80_p95": mild_res,
            "ood_extreme_gt_p99": ext_res,
        },
        "degradation_ratios": {
            "energy_mae_mild_over_id": round(mild_res["energy_mae_mev"] / max(id_res["energy_mae_mev"], 1e-9), 3),
            "energy_mae_extreme_over_id": round(ext_res["energy_mae_mev"] / max(id_res["energy_mae_mev"], 1e-9), 3),
            "force_mae_mild_over_id": round(mild_res["force_mae_mev_ang"] / max(id_res["force_mae_mev_ang"], 1e-9), 3),
            "force_mae_extreme_over_id": round(ext_res["force_mae_mev_ang"] / max(id_res["force_mae_mev_ang"], 1e-9), 3),
        },
        "force_magnitude_bins": force_bins,
        "bond_stretch_curve": stretch_rows,
    }
