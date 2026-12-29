"""Publication-grade figure generation and markdown report rendering for P3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.size": 9.8,
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.8,
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def generate_p3_figures(
    mlip_summary: dict[str, Any],
    pinn_summary: dict[str, Any],
    gpu_summary: dict[str, Any],
    figures_dir: str | Path,
) -> list[Path]:
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # =========================================================================
    # Fig 1: MLIP Architecture Ablation & Transfer Fine-Tuning (Aspirin DFT)
    # =========================================================================
    models = mlip_summary["models"]
    order = [
        ("conservative_full", "Cons.\n(E+F, 2k)"),
        ("direct_full", "Direct-F\n(E+F, 2k)"),
        ("energy_only_full", "Cons.\n(E-Only, 2k)"),
        ("scratch_low200", "Scratch\n(200)"),
        ("finetuned_low200", "Uracil->Asp.\nFT (200)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in models]
    colors_m = ["#2563eb", "#f59e0b", "#dc2626", "#94a3b8", "#0d9488"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    x = np.arange(len(present))
    f_vals = [models[k]["test_id"]["force_mae_mev_ang"] for k, _ in present]
    e_vals = [models[k]["test_id"]["energy_mae_mev"] for k, _ in present]

    bars_f = axes[0].bar(x, f_vals, color=colors_m[: len(present)], width=0.58)
    axes[0].set_yscale("log")
    axes[0].set_ylim(min(f_vals) * 0.55, max(f_vals) * 2.4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in present], fontsize=8.8)
    axes[0].set_ylabel("Force MAE (meV/Å, log scale)")
    axes[0].set_title("MD17 Aspirin ID Test: Force MAE (Ablation & Transfer FT)", pad=10)
    axes[0].grid(axis="y", alpha=0.25, which="both")
    for b, v in zip(bars_f, f_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    bars_e = axes[1].bar(x, e_vals, color=colors_m[: len(present)], width=0.58)
    axes[1].set_yscale("log")
    axes[1].set_ylim(min(e_vals) * 0.55, max(e_vals) * 2.4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in present], fontsize=8.8)
    axes[1].set_ylabel("Total Energy MAE (meV, log scale)")
    axes[1].set_title("MD17 Aspirin ID Test: Total Energy MAE (21 Atoms)", pad=10)
    axes[1].grid(axis="y", alpha=0.25, which="both")
    for b, v in zip(bars_e, e_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    p1 = out_dir / "fig01_mlip_ablations_and_finetune.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # =========================================================================
    # Fig 2: Physics Conservation Audit & 500-Step NVE Velocity-Verlet Drift
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    cons_c = models["conservative_full"]["conservation"]
    cons_d = models["direct_full"]["conservation"]

    metric_specs = [
        ("se3_force_equivariance_mean_mev_ang", "SE(3) Force\nEquiv. (meV/Å)"),
        ("newton_3rd_law_net_force_mean_mev_ang", "Newton 3rd Law\n|ΣF| (meV/Å)"),
        ("fd_energy_force_mae_mev_ang", "E-F Finite-Diff\nErr (meV/Å)"),
        ("curl_closed_loop_work_mean_mev", "Closed-Loop\nCurl |∮F·dr| (meV)"),
    ]
    xc = np.arange(len(metric_specs))
    w = 0.34
    vc = [max(cons_c[k], 1e-6) for k, _ in metric_specs]
    vd = [max(cons_d[k], 1e-6) for k, _ in metric_specs]
    b1 = axes[0].bar(xc - w / 2, vc, width=w, label="Conservative Autograd (F = -∇E)", color="#2563eb")
    b2 = axes[0].bar(xc + w / 2, vd, width=w, label="Direct-Force Vector Head", color="#f59e0b")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-6, max(max(vc), max(vd)) * 8.0)
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels([lbl for _, lbl in metric_specs], fontsize=8.5)
    axes[0].set_ylabel("Violation Residual (log scale)")
    axes[0].set_title("Deterministic Physical Conservation & Symmetry Audit", pad=10)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[0].grid(axis="y", alpha=0.25, which="both")
    for b, v in zip(b1, vc):
        axes[0].text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.1e}" if v < 0.01 else f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
    for b, v in zip(b2, vd):
        axes[0].text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.1e}" if v < 0.01 else f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)

    # Right: NVE MD Total Energy Drift
    nve_keys = [
        ("conservative_full", "Conservative (E+F)", "#2563eb", "-"),
        ("direct_full", "Direct-Force Head", "#f59e0b", "--"),
        ("energy_only_full", "Energy-Only (Cons.)", "#dc2626", ":"),
    ]
    for mk, lbl, col, ls in nve_keys:
        if mk not in models or "nve_md" not in models[mk]:
            continue
        nve = models[mk]["nve_md"]
        tr = nve["trajectory"]
        status = f"exploded @{nve['explode_step']}" if nve["exploded"] else f"|ΔE|={nve['final_abs_drift_mev_per_atom']:.2f} meV/at"
        axes[1].plot(tr["time_fs"], tr["delta_e_tot_mev_per_atom"], label=f"{lbl} ({status})", color=col, linestyle=ls, linewidth=2.0)
    axes[1].axhline(0.0, color="#64748b", linewidth=0.8, linestyle="-.")
    axes[1].set_xlabel("Simulation Time (fs, Δt = 0.5 fs, T0 = 300 K)")
    axes[1].set_ylabel("Total Energy Drift ΔE_tot (meV / atom)")
    axes[1].set_title("500-Step NVE Velocity-Verlet MD Energy Conservation", pad=10)
    axes[1].legend(frameon=False, fontsize=8.2, loc="best")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    p2 = out_dir / "fig02_physics_conservation_and_nve.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # =========================================================================
    # Fig 3: Real MD17 OOD Extrapolation Diagnosis (Regimes + Force Bins + Stretch)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7))
    reg_keys = [("id_p0_p80", "ID\n(≤P80)"), ("ood_mild_p80_p95", "OOD-Mild\n(P80–P95)"), ("ood_extreme_gt_p99", "OOD-Extreme\n(>P99)")]
    cmp_models = [
        ("conservative_full", "Conservative (2k)", "#2563eb"),
        ("direct_full", "Direct-Force (2k)", "#f59e0b"),
        ("finetuned_low200", "Uracil->Asp FT (200)", "#0d9488"),
    ]
    xr = np.arange(len(reg_keys))
    wr = 0.25
    for idx, (mk, lbl, col) in enumerate(cmp_models):
        if mk not in models:
            continue
        ood_m = models[mk]["ood"]
        vals = [ood_m["regimes"][rk]["force_mae_mev_ang"] for rk, _ in reg_keys]
        bars = axes[0].bar(xr + (idx - 1) * wr, vals, width=wr, label=lbl, color=col)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(xr)
    axes[0].set_xticklabels([lbl for _, lbl in reg_keys])
    axes[0].set_ylabel("Force MAE (meV/Å)")
    axes[0].set_title("Energy-Tail OOD Degradation (Real DFT)", pad=10)
    axes[0].legend(frameon=False, fontsize=7.8, loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Force-Magnitude Bin Error & Bias (Conservative Full)
    fbins = models["conservative_full"]["ood"]["force_magnitude_bins"]
    blbls = [r["bin_ev_ang"] for r in fbins]
    bmae = [r["force_vec_mae_mev_ang"] for r in fbins]
    bbias = [r["norm_bias_mev_ang"] for r in fbins]
    xb = np.arange(len(blbls))
    axes[1].bar(xb, bmae, width=0.55, color="#3b82f6", alpha=0.85, label="Vector Error MAE")
    ax1_r = axes[1].twinx()
    ax1_r.plot(xb, bbias, color="#dc2626", marker="o", linewidth=2.0, label="Norm Bias (Pred - True)")
    ax1_r.axhline(0.0, color="#dc2626", linestyle="--", linewidth=0.8, alpha=0.6)
    ax1_r.spines["top"].set_visible(False)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(blbls, fontsize=8.0, rotation=20)
    axes[1].set_xlabel("True DFT Force Magnitude |F| Bin (eV/Å)")
    axes[1].set_ylabel("Vector Force MAE (meV/Å)", color="#1d4ed8")
    ax1_r.set_ylabel("Magnitude Bias (meV/Å)", color="#dc2626")
    axes[1].set_title("High-Force Tail Calibration Bias (Cons. 2k)", pad=10)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Radial Bond-Stretch Stress Curve
    for mk, lbl, col in [("conservative_full", "Conservative (2k)", "#2563eb"), ("direct_full", "Direct-Force (2k)", "#f59e0b"), ("energy_only_full", "Energy-Only (2k)", "#dc2626")]:
        if mk not in models:
            continue
        sc = models[mk]["ood"]["bond_stretch_curve"]
        xs = [r["scale_factor"] for r in sc]
        de = [r.get("delta_energy_ev", r["energy_ev"]) for r in sc]
        axes[2].plot(xs, de, marker="o", linewidth=2.0, label=lbl, color=col)
    axes[2].axvline(1.0, color="#64748b", linestyle="--", linewidth=0.9)
    axes[2].set_ylim(-2.2, 16.5)
    axes[2].set_xlabel("Uniform Coordinate Scale α (r / r_eq)")
    axes[2].set_ylabel("Predicted ΔE(α) - E(1.0) (eV)")
    axes[2].set_title("Geometric Compression / Stretch Extrapolation", pad=10)
    axes[2].legend(frameon=False, fontsize=7.8, loc="upper center")
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    p3 = out_dir / "fig03_ood_extrapolation_diagnosis.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # =========================================================================
    # Fig 4: 2D Semiconductor Thermal PINN (Soft-BC vs Hard-BC + OOD)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6))
    hard_sc = pinn_summary["hard"]["scenarios"]
    soft_sc = pinn_summary["soft"]["scenarios"]

    # Top-Left: Exact 2D FD Reference (OOD Corner Hotspot)
    u_fd = np.asarray(hard_sc["ood_corner"]["grid_preview"]["u_fd"])
    u_hp = np.asarray(hard_sc["ood_corner"]["grid_preview"]["u_pred"])
    im0 = axes[0, 0].imshow(u_fd.T, origin="lower", extent=[0, 1, 0, 1], cmap="inferno")
    axes[0, 0].set_title("Exact 2D FD Reference ΔT (OOD Corner: cx=0.18, cy=0.82)", pad=8)
    axes[0, 0].set_xlabel("Normalized Die X")
    axes[0, 0].set_ylabel("Normalized Die Y")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04, label="ΔT (K)")

    # Top-Right: Hard-BC PINN Absolute Error Map on OOD Corner
    abs_err = np.abs(u_hp - u_fd)
    im1 = axes[0, 1].imshow(abs_err.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma")
    axes[0, 1].set_title(f"Hard-BC PINN |Error| Map on OOD Corner (L2={hard_sc['ood_corner']['rel_l2_error_pct']:.2f}%)", pad=8)
    axes[0, 1].set_xlabel("Normalized Die X")
    axes[0, 1].set_ylabel("Normalized Die Y")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04, label="|ΔT_pred - ΔT_FD| (K)")

    # Bottom-Left: Relative L2 Error across 4 scenarios (Soft-BC vs Hard-BC)
    sc_order = [
        ("id_center", "ID:\nCenter"),
        ("id_offset", "ID:\nOffset"),
        ("ood_corner", "OOD:\nCorner"),
        ("ood_overload", "OOD:\n2.2x Power"),
    ]
    xs_p = np.arange(len(sc_order))
    wp = 0.34
    v_soft = [soft_sc[k]["rel_l2_error_pct"] for k, _ in sc_order]
    v_hard = [hard_sc[k]["rel_l2_error_pct"] for k, _ in sc_order]
    bs = axes[1, 0].bar(xs_p - wp / 2, v_soft, width=wp, label="Soft-BC Penalty PINN", color="#f59e0b")
    bh = axes[1, 0].bar(xs_p + wp / 2, v_hard, width=wp, label="Hard-BC Ansatz PINN (Exact BC)", color="#2563eb")
    for b, v in zip(bs, v_soft):
        axes[1, 0].text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8)
    for b, v in zip(bh, v_hard):
        axes[1, 0].text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8)
    axes[1, 0].set_xticks(xs_p)
    axes[1, 0].set_xticklabels([lbl for _, lbl in sc_order])
    axes[1, 0].set_ylim(0, max(max(v_soft), max(v_hard)) * 1.24)
    axes[1, 0].set_ylabel("Relative L2 Field Error (%)")
    axes[1, 0].set_title("2D Thermal PINN: ID vs. OOD Accuracy (Soft-BC vs. Hard-BC)", pad=8)
    axes[1, 0].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[1, 0].grid(axis="y", alpha=0.25)

    # Bottom-Right: PDE Training Residual Convergence
    lc_s = pinn_summary["soft"]["loss_curve"]
    lc_h = pinn_summary["hard"]["loss_curve"]
    axes[1, 1].plot(lc_s["epochs"], lc_s["pde_loss_norm"], label=f"Soft-BC PDE Loss (BC Max={soft_sc['id_center']['boundary_max_err_k']:.3f} K)", color="#f59e0b", linewidth=2.0)
    axes[1, 1].plot(lc_h["epochs"], lc_h["pde_loss_norm"], label=f"Hard-BC PDE Loss (BC Max={hard_sc['id_center']['boundary_max_err_k']:.1e} K)", color="#2563eb", linewidth=2.0)
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xlabel("Training Epoch")
    axes[1, 1].set_ylabel("Normalized PDE Residual MSE (log)")
    axes[1, 1].set_title("PDE Residual Convergence & Boundary Consistency", pad=8)
    axes[1, 1].legend(frameon=False, fontsize=8.2, loc="center right")
    axes[1, 1].grid(alpha=0.25, which="both")

    fig.tight_layout()
    p4 = out_dir / "fig04_pinn_thermal_bc_and_ood.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # =========================================================================
    # Fig 5: NVIDIA GPU Inference Acceleration (FP32 / BF16 / torch.compile)
    # =========================================================================
    mlip_g = gpu_summary["mlip"]
    pinn_g = gpu_summary["pinn"]
    mode_styles = {
        "fp32_eager": ("FP32 Eager", "#64748b", "-o"),
        "bf16_amp_eager": ("BF16 AMP Eager", "#f59e0b", "-s"),
        "fp32_compile": ("FP32 torch.compile", "#2563eb", "-^"),
        "bf16_amp_compile": ("BF16 torch.compile", "#0d9488", "-D"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6))
    bs_m = mlip_g["batch_sizes"]
    for mode, (lbl, col, fmt) in mode_styles.items():
        if mode not in mlip_g["modes"]:
            continue
        ys = []
        xs_ok = []
        for B in bs_m:
            row = mlip_g["models"]["conservative_autograd"][str(B)].get(mode, {})
            if row.get("status") == "ok":
                xs_ok.append(B)
                ys.append(row["throughput_structs_per_s"])
        if xs_ok:
            axes[0, 0].plot(xs_ok, ys, fmt, color=col, linewidth=2.0, label=lbl)
    axes[0, 0].set_xscale("log", base=2)
    axes[0, 0].set_xticks(bs_m)
    axes[0, 0].set_xticklabels([str(b) for b in bs_m])
    axes[0, 0].set_xlabel("Batch Size (Aspirin Structures, 21 Atoms each)")
    axes[0, 0].set_ylabel("Throughput (structures / s)")
    axes[0, 0].set_title(f"MLIP Conservative (Autograd Force) Throughput ({gpu_summary['hardware']['device_name']})", pad=8)
    axes[0, 0].legend(frameon=False, fontsize=8.2, loc="upper left")
    axes[0, 0].grid(alpha=0.25)

    # Top-Right: Peak Batch (max B) Throughput & Peak VRAM Comparison (Conservative vs Direct-Force)
    b_max = str(bs_m[-1])
    avail_modes = [m for m in mode_styles if m in mlip_g["modes"]]
    xg = np.arange(len(avail_modes))
    wg = 0.34
    t_cons = [mlip_g["models"]["conservative_autograd"][b_max].get(m, {}).get("throughput_structs_per_s", 0.0) for m in avail_modes]
    t_dir = [mlip_g["models"]["direct_force_head"][b_max].get(m, {}).get("throughput_structs_per_s", 0.0) for m in avail_modes]
    bc_b = axes[0, 1].bar(xg - wg / 2, t_cons, width=wg, label=f"Conservative (B={b_max})", color="#2563eb")
    bd_b = axes[0, 1].bar(xg + wg / 2, t_dir, width=wg, label=f"Direct-Force (B={b_max})", color="#f59e0b")
    for b, v in zip(bc_b, t_cons):
        if v > 0:
            axes[0, 1].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.5)
    for b, v in zip(bd_b, t_dir):
        if v > 0:
            axes[0, 1].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.5)
    axes[0, 1].set_xticks(xg)
    axes[0, 1].set_xticklabels([mode_styles[m][0].replace(" ", "\n") for m in avail_modes], fontsize=8.5)
    axes[0, 1].set_ylim(0, max(max(t_cons), max(t_dir), 1.0) * 1.22)
    axes[0, 1].set_ylabel("Throughput (structures / s)")
    axes[0, 1].set_title(f"Peak Throughput at B={b_max}: Conservative vs Direct-Force", pad=8)
    axes[0, 1].legend(frameon=False, fontsize=8.2, loc="upper left")
    axes[0, 1].grid(axis="y", alpha=0.25)

    # Bottom-Left: PINN 2nd-Order Laplacian Throughput vs Batch Size
    bs_p = pinn_g["batch_sizes"]
    for mode, (lbl, col, fmt) in mode_styles.items():
        if mode not in pinn_g["modes"]:
            continue
        ys = []
        xs_ok = []
        for B in bs_p:
            row = pinn_g["workloads"]["laplacian_pde_residual"][str(B)].get(mode, {})
            if row.get("status") == "ok":
                xs_ok.append(B)
                ys.append(row["throughput_points_per_s"] / 1e6)
        if xs_ok:
            axes[1, 0].plot(xs_ok, ys, fmt, color=col, linewidth=2.0, label=lbl)
    axes[1, 0].set_xscale("log", base=2)
    axes[1, 0].set_xticks(bs_p)
    axes[1, 0].set_xticklabels([f"{b//1024}k" if b >= 1024 else str(b) for b in bs_p])
    axes[1, 0].set_xlabel("Collocation Points per Batch")
    axes[1, 0].set_ylabel("Throughput (Million pts / s)")
    axes[1, 0].set_title("PINN 2nd-Order Laplacian Autograd Throughput", pad=8)
    axes[1, 0].legend(frameon=False, fontsize=8.2, loc="upper left")
    axes[1, 0].grid(alpha=0.25)

    # Bottom-Right: Numerical Precision Drift vs FP32 Eager (Log Scale, truthful status handling)
    drift_modes = [m for m in ("bf16_amp_eager", "fp32_compile", "bf16_amp_compile") if m in mlip_g["modes"]]
    if drift_modes:
        b_mid = str(bs_m[min(2, len(bs_m) - 1)])
        bp_last = str(bs_p[-1])
        d_mlip = [
            mlip_g["models"]["conservative_autograd"][b_mid].get(m, {}).get("force_drift_mae_mev_ang", None)
            for m in drift_modes
        ]
        d_pinn_fwd = [
            pinn_g["workloads"]["field_forward"][bp_last].get(m, {}).get("numeric_drift_rel_pct", None)
            for m in drift_modes
        ]
        d_pinn_lap = [
            (
                pinn_g["workloads"]["laplacian_pde_residual"][bp_last][m].get("numeric_drift_rel_pct", None)
                if pinn_g["workloads"]["laplacian_pde_residual"][bp_last].get(m, {}).get("status") == "ok"
                else None
            )
            for m in drift_modes
        ]
        xd = np.arange(len(drift_modes))
        w3 = 0.25
        y_mlip = [max(v, 1e-5) if v is not None else 0.0 for v in d_mlip]
        y_pfwd = [max(v, 1e-5) if v is not None else 0.0 for v in d_pinn_fwd]
        y_plap = [max(v, 1e-5) if v is not None else 0.0 for v in d_pinn_lap]

        b_dm = axes[1, 1].bar(xd - w3, y_mlip, width=w3, label="MLIP Force Drift (meV/Å)", color="#2563eb")
        b_df = axes[1, 1].bar(xd, y_pfwd, width=w3, label="PINN Field u Rel Drift (%)", color="#0d9488")
        b_dl = axes[1, 1].bar(xd + w3, y_plap, width=w3, label="PINN ∇²u Rel Drift (%)", color="#dc2626")

        axes[1, 1].set_yscale("log")
        axes[1, 1].set_ylim(1e-5, 1e2)
        axes[1, 1].set_xticks(xd)
        axes[1, 1].set_xticklabels([mode_styles[m][0].replace(" ", "\n") for m in drift_modes], fontsize=8.5)
        axes[1, 1].set_ylabel("Numerical Drift vs FP32 Eager (log)")
        axes[1, 1].set_title("Precision-Speed Trade-Off: Numerical Drift Audit", pad=8)
        axes[1, 1].legend(frameon=False, fontsize=7.8, loc="upper center", ncol=2)
        axes[1, 1].grid(axis="y", alpha=0.25, which="both")

        for b, raw_v in zip(b_dm, d_mlip):
            if raw_v is not None:
                lbl = f"{raw_v:.1e}" if raw_v < 0.01 else f"{raw_v:.2f}"
                axes[1, 1].text(b.get_x() + b.get_width() / 2, max(raw_v, 1e-5) * 1.25, lbl, ha="center", va="bottom", fontsize=7.3)
        for b, raw_v in zip(b_df, d_pinn_fwd):
            if raw_v is not None:
                lbl = "0.0%" if raw_v == 0.0 else f"{raw_v:.2f}%"
                axes[1, 1].text(b.get_x() + b.get_width() / 2, max(raw_v, 1e-5) * 1.25, lbl, ha="center", va="bottom", fontsize=7.3)
        for b, raw_v in zip(b_dl, d_pinn_lap):
            if raw_v is not None:
                axes[1, 1].text(b.get_x() + b.get_width() / 2, max(raw_v, 1e-5) * 1.25, f"{raw_v:.2f}%", ha="center", va="bottom", fontsize=7.3)
            else:
                axes[1, 1].text(b.get_x() + b.get_width() / 2, 2.5e-5, "N/A\n(2nd-bwd)", ha="center", va="bottom", fontsize=6.6, color="#991b1b")
    else:
        axes[1, 1].text(0.5, 0.5, "CUDA BF16 / compile drift\nmeasured on GPU run", ha="center", va="center")
        axes[1, 1].axis("off")

    fig.tight_layout()
    p5 = out_dir / "fig05_gpu_precision_compile_bench.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    return saved


def render_p3_markdown(
    mlip_summary: dict[str, Any],
    pinn_summary: dict[str, Any],
    gpu_summary: dict[str, Any],
) -> str:
    hw = gpu_summary["hardware"]
    models = mlip_summary["models"]
    lines = [
        f"# P3 Verified MLIP & PINN GPU Benchmark Report (`{hw['device_name']}`)",
        "",
        f"- **Hardware**: `{hw['device_name']}` (`{hw['vram_gb']} GB` VRAM), PyTorch `{hw['torch_version']}`, BF16 supported: `{hw['bf16_supported']}`",
        "",
        "## 1. Real MD17 Aspirin DFT Ablation & Transfer Fine-Tuning",
        "",
        "| Model Variant | Train Frames | Force Mode | ID E MAE (meV) | ID F MAE (meV/Å) | OOD-Mild F MAE | OOD-Extreme F MAE | Ext/ID Ratio | Train Time (s) |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in ("conservative_full", "direct_full", "energy_only_full", "scratch_low200", "finetuned_low200"):
        if k not in models:
            continue
        m = models[k]
        r_id = m["ood"]["regimes"]["id_p0_p80"]
        r_m = m["ood"]["regimes"]["ood_mild_p80_p95"]
        r_e = m["ood"]["regimes"]["ood_extreme_gt_p99"]
        ratio = m["ood"]["degradation_ratios"]["force_mae_extreme_over_id"]
        lines.append(
            f"| `{k}` | {m['train']['n_train']:,} | `{m['train']['force_mode']}` | "
            f"{r_id['energy_mae_mev']:.2f} | **{r_id['force_mae_mev_ang']:.2f}** | "
            f"{r_m['force_mae_mev_ang']:.2f} | {r_e['force_mae_mev_ang']:.2f} | "
            f"`{ratio:.2f}x` | {m['train']['train_seconds']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Deterministic Physical Conservation & 500-Step NVE Velocity-Verlet MD",
            "",
            "| Model Variant | SE(3) F Equiv (meV/Å) | Newton 3rd Law `|ΣF|` | E-F Finite-Diff Err | Closed-Loop Curl `|∮F·dr|` (meV) | NVE Final Drift (meV/at) | NVE Max Drift | Exploded? |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for k in ("conservative_full", "direct_full", "energy_only_full"):
        if k not in models:
            continue
        c = models[k]["conservation"]
        nve = models[k]["nve_md"]
        lines.append(
            f"| `{k}` | {c['se3_force_equivariance_mean_mev_ang']:.5f} | "
            f"{c['newton_3rd_law_net_force_mean_mev_ang']:.5f} | "
            f"{c['fd_energy_force_mae_mev_ang']:.3f} | "
            f"{c['curl_closed_loop_work_mean_mev']:.5f} | "
            f"{nve['final_abs_drift_mev_per_atom']:.3f} | "
            f"{nve['max_abs_drift_mev_per_atom']:.3f} | "
            f"`{nve['exploded']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. 2D Semiconductor Thermal PINN (Soft-BC vs Hard-BC & OOD Extrapolation)",
            "",
            "| Scenario | Regime | Soft-BC Rel L2 (%) | Hard-BC Rel L2 (%) | Soft-BC Boundary Max (K) | Hard-BC Boundary Max (K) | Soft Peak Err (K) | Hard Peak Err (K) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sc_name in ("id_center", "id_offset", "ood_corner", "ood_overload"):
        s = pinn_summary["soft"]["scenarios"][sc_name]
        h = pinn_summary["hard"]["scenarios"][sc_name]
        lines.append(
            f"| `{sc_name}` | `{s['regime']}` | {s['rel_l2_error_pct']:.3f}% | **{h['rel_l2_error_pct']:.3f}%** | "
            f"{s['boundary_max_err_k']:.4f} | **{h['boundary_max_err_k']:.6f}** | "
            f"{s['peak_abs_err_k']:.3f} | {h['peak_abs_err_k']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. GPU Inference Acceleration & Precision Drift Benchmark",
            "",
            "| Workload | Batch | Mode | Median Lat (ms) | Throughput | Speedup vs FP32 | Peak VRAM (MB) | Numerical Drift vs FP32 |",
            "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    mlip_g = gpu_summary["mlip"]
    for tag in ("conservative_autograd", "direct_force_head"):
        for B in mlip_g["batch_sizes"]:
            for mode in mlip_g["modes"]:
                r = mlip_g["models"][tag][str(B)].get(mode, {})
                if r.get("status") != "ok":
                    lines.append(f"| `mlip/{tag}` | {B} | `{mode}` | ERR | - | - | - | `{r.get('error', 'err')[:60]}` |")
                else:
                    lines.append(
                        f"| `mlip/{tag}` | {B} | `{mode}` | {r['latency_median_ms']:.3f} | "
                        f"{r['throughput_structs_per_s']:,.1f} str/s | `{r.get('speedup_vs_fp32_eager', 1.0):.2f}x` | "
                        f"{r['peak_vram_mb']:.1f} | F={r.get('force_drift_mae_mev_ang', 0.0):.4f} meV/Å |"
                    )
    pinn_g = gpu_summary["pinn"]
    b_p_last = pinn_g["batch_sizes"][-1]
    for wl in ("field_forward", "laplacian_pde_residual"):
        for mode in pinn_g["modes"]:
            r = pinn_g["workloads"][wl][str(b_p_last)].get(mode, {})
            if r.get("status") == "ok":
                lines.append(
                    f"| `pinn/{wl}` | {b_p_last:,} | `{mode}` | {r['latency_median_ms']:.3f} | "
                    f"{r['throughput_points_per_s']/1e6:.2f} Mpts/s | `{r.get('speedup_vs_fp32_eager', 1.0):.2f}x` | "
                    f"{r['peak_vram_mb']:.1f} | rel={r.get('numeric_drift_rel_pct', 0.0):.4f}% |"
                )

    lines.append("")
    return "\n".join(lines)
