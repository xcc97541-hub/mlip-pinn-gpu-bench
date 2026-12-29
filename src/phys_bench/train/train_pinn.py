"""Training and OOD evaluation for 2D Semiconductor Parametric Thermal PINN (Soft-BC vs Hard-BC)."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
import torch

from phys_bench.models.thermal_pinn import (
    SemiconductorThermalPINN,
    ThermalProblemSpec,
    solve_2d_thermal_fd,
)

PINN_EVAL_SCENARIOS: list[dict[str, Any]] = [
    {"name": "id_center", "regime": "ID", "cx": 0.50, "cy": 0.50, "power_scale": 1.00},
    {"name": "id_offset", "regime": "ID", "cx": 0.35, "cy": 0.65, "power_scale": 1.20},
    {"name": "ood_corner", "regime": "OOD_spatial", "cx": 0.18, "cy": 0.82, "power_scale": 1.00},
    {"name": "ood_overload", "regime": "OOD_power", "cx": 0.50, "cy": 0.50, "power_scale": 2.20},
]


def _sample_interior(n: int, device: torch.device) -> torch.Tensor:
    xy = torch.rand((n, 2), device=device)
    cx = 0.30 + 0.40 * torch.rand((n, 1), device=device)
    cy = 0.30 + 0.40 * torch.rand((n, 1), device=device)
    p = 0.60 + 0.80 * torch.rand((n, 1), device=device)
    return torch.cat([xy, cx, cy, p], dim=-1)


def _sample_boundary(n: int, device: torch.device) -> torch.Tensor:
    m = max(n // 4, 1)
    t = torch.rand((m, 1), device=device)
    zeros = torch.zeros((m, 1), device=device)
    ones = torch.ones((m, 1), device=device)
    b0 = torch.cat([t, zeros], dim=-1)
    b1 = torch.cat([t, ones], dim=-1)
    b2 = torch.cat([zeros, t], dim=-1)
    b3 = torch.cat([ones, t], dim=-1)
    xy = torch.cat([b0, b1, b2, b3], dim=0)
    k = xy.shape[0]
    cx = 0.30 + 0.40 * torch.rand((k, 1), device=device)
    cy = 0.30 + 0.40 * torch.rand((k, 1), device=device)
    p = 0.60 + 0.80 * torch.rand((k, 1), device=device)
    return torch.cat([xy, cx, cy, p], dim=-1)


def _evaluate_pinn_scenario(
    model: SemiconductorThermalPINN,
    scenario: dict[str, Any],
    device: torch.device,
    *,
    nx: int = 81,
    ny: int = 81,
    spec: ThermalProblemSpec = ThermalProblemSpec(),
) -> dict[str, Any]:
    model.eval()
    X, Y, u_fd = solve_2d_thermal_fd(
        scenario["cx"], scenario["cy"], scenario["power_scale"], nx=nx, ny=ny, spec=spec
    )
    pts = np.stack(
        [
            X.reshape(-1),
            Y.reshape(-1),
            np.full(X.size, scenario["cx"]),
            np.full(X.size, scenario["cy"]),
            np.full(X.size, scenario["power_scale"]),
        ],
        axis=-1,
    ).astype(np.float32)

    pts_t = torch.as_tensor(pts, device=device)
    with torch.no_grad():
        u_pred = model(pts_t).cpu().numpy().reshape(nx, ny)

    # PDE residual on interior grid
    int_mask = np.zeros((nx, ny), dtype=bool)
    int_mask[1:-1, 1:-1] = True
    pts_int = torch.tensor(pts[int_mask.reshape(-1)], device=device, dtype=torch.float32, requires_grad=True)
    res_int = model.pde_residual(pts_int, spec=spec, create_graph=False).detach().cpu().numpy().reshape(-1)
    pde_res_rms = float(np.sqrt(np.mean(res_int**2)))

    # Boundary residual (true u = 0 on all 4 edges)
    bc_vals = np.concatenate([u_pred[0, :], u_pred[-1, :], u_pred[:, 0], u_pred[:, -1]])
    bc_mae = float(np.mean(np.abs(bc_vals)))
    bc_max = float(np.max(np.abs(bc_vals)))

    err = u_pred - u_fd
    rel_l2_pct = float(np.linalg.norm(err) / max(np.linalg.norm(u_fd), 1e-12) * 100.0)
    mae_k = float(np.mean(np.abs(err)))
    peak_true_k = float(np.max(u_fd))
    peak_pred_k = float(np.max(u_pred))

    # Downsample 2D grid by stride 2 (41x41) for clean figure generation
    stride = 2 if nx >= 41 else 1
    return {
        "name": scenario["name"],
        "regime": scenario["regime"],
        "cx": scenario["cx"],
        "cy": scenario["cy"],
        "power_scale": scenario["power_scale"],
        "rel_l2_error_pct": round(rel_l2_pct, 3),
        "field_mae_k": round(mae_k, 4),
        "peak_true_delta_t_k": round(peak_true_k, 3),
        "peak_pred_delta_t_k": round(peak_pred_k, 3),
        "peak_abs_err_k": round(abs(peak_pred_k - peak_true_k), 4),
        "boundary_mae_k": round(bc_mae, 6),
        "boundary_max_err_k": round(bc_max, 6),
        "pde_residual_rms": round(pde_res_rms, 3),
        "grid_preview": {
            "u_fd": np.round(u_fd[::stride, ::stride], 3).tolist(),
            "u_pred": np.round(u_pred[::stride, ::stride], 3).tolist(),
        },
    }


def train_single_pinn(
    bc_mode: Literal["soft", "hard"],
    device: torch.device,
    *,
    hidden_dim: int = 128,
    n_layers: int = 5,
    n_collocation: int = 4096,
    n_boundary: int = 512,
    epochs: int = 2500,
    lr: float = 2e-3,
    bc_weight_soft: float = 25.0,
    nx_fd: int = 81,
    ny_fd: int = 81,
    seed: int = 42,
) -> tuple[SemiconductorThermalPINN, dict[str, Any]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    spec = ThermalProblemSpec()
    model = SemiconductorThermalPINN(hidden_dim=hidden_dim, n_layers=n_layers, bc_mode=bc_mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.03)

    log_epochs: list[int] = []
    log_pde_loss: list[float] = []
    log_bc_loss: list[float] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        pts_int = _sample_interior(n_collocation, device).requires_grad_(True)
        res = model.pde_residual(pts_int, spec=spec, create_graph=True) / spec.q0_k_per_unit2
        loss_pde = torch.mean(res * res)

        if bc_mode == "soft":
            pts_bc = _sample_boundary(n_boundary, device)
            u_bc = model(pts_bc) / model.u_scale
            loss_bc = torch.mean(u_bc * u_bc)
            loss = loss_pde + bc_weight_soft * loss_bc
        else:
            loss_bc = torch.zeros((), device=device)
            loss = loss_pde

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if ep == 1 or ep % max(epochs // 25, 1) == 0 or ep == epochs:
            log_epochs.append(ep)
            log_pde_loss.append(round(float(loss_pde.item()), 6))
            log_bc_loss.append(round(float(loss_bc.item()), 6))

    train_seconds = round(time.perf_counter() - t0, 2)
    scenarios = [
        _evaluate_pinn_scenario(model, sc, device, nx=nx_fd, ny=ny_fd, spec=spec)
        for sc in PINN_EVAL_SCENARIOS
    ]

    return model, {
        "bc_mode": bc_mode,
        "n_params": model.count_parameters(),
        "epochs": int(epochs),
        "train_seconds": train_seconds,
        "loss_curve": {
            "epochs": log_epochs,
            "pde_loss_norm": log_pde_loss,
            "bc_loss_norm": log_bc_loss,
        },
        "scenarios": {sc["name"]: sc for sc in scenarios},
    }


def run_pinn_benchmark_suite(
    device: torch.device,
    *,
    cfg: dict[str, Any],
    seed: int = 42,
) -> tuple[dict[str, SemiconductorThermalPINN], dict[str, Any]]:
    models: dict[str, SemiconductorThermalPINN] = {}
    results: dict[str, Any] = {}
    for mode in ("soft", "hard"):
        m, res = train_single_pinn(
            bc_mode=mode,
            device=device,
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            n_layers=int(cfg.get("n_layers", 5)),
            n_collocation=int(cfg.get("n_collocation", 4096)),
            n_boundary=int(cfg.get("n_boundary", 512)),
            epochs=int(cfg.get("epochs", 2500)),
            lr=float(cfg.get("lr", 2e-3)),
            bc_weight_soft=float(cfg.get("bc_weight_soft", 25.0)),
            nx_fd=int(cfg.get("nx_fd", 81)),
            ny_fd=int(cfg.get("ny_fd", 81)),
            seed=seed,
        )
        models[mode] = m
        results[mode] = res
    return models, results
