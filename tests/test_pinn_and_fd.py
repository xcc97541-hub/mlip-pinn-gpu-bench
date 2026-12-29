"""Unit tests for 2D silicon die FD reference solver and Hard-BC vs Soft-BC Thermal PINN."""

from __future__ import annotations

import numpy as np
import torch

from phys_bench.models.thermal_pinn import (
    SemiconductorThermalPINN,
    ThermalProblemSpec,
    solve_2d_thermal_fd,
)
from phys_bench.train.train_pinn import train_single_pinn


def test_fd_solver_symmetry_positivity_and_bc() -> None:
    X, Y, u = solve_2d_thermal_fd(0.5, 0.5, 1.0, nx=41, ny=41)
    assert X.shape == (41, 41)
    # Exact zero Dirichlet boundary
    assert np.max(np.abs(u[0, :])) == 0.0
    assert np.max(np.abs(u[-1, :])) == 0.0
    assert np.max(np.abs(u[:, 0])) == 0.0
    assert np.max(np.abs(u[:, -1])) == 0.0
    # Strict positivity inside die and exact x<->y symmetry for centered hotspot
    assert u[20, 20] > 15.0
    assert np.allclose(u, u.T, atol=1e-10)
    # Linearity in power_scale
    _, _, u2 = solve_2d_thermal_fd(0.5, 0.5, 2.0, nx=41, ny=41)
    assert np.allclose(u2, 2.0 * u, rtol=1e-10)


def test_hard_bc_pinn_exact_zero_boundary_and_autograd_pde() -> None:
    model = SemiconductorThermalPINN(hidden_dim=32, n_layers=3, bc_mode="hard")
    # Points lying on all 4 edges x=0, x=1, y=0, y=1
    bc_pts = torch.tensor(
        [
            [0.0, 0.3, 0.5, 0.5, 1.0],
            [1.0, 0.7, 0.4, 0.6, 1.2],
            [0.2, 0.0, 0.5, 0.5, 0.8],
            [0.9, 1.0, 0.6, 0.4, 1.1],
        ],
        dtype=torch.float32,
    )
    with torch.no_grad():
        u_bc = model(bc_pts)
    assert float(torch.max(torch.abs(u_bc)).item()) == 0.0

    # Autograd 2nd-order Laplacian PDE residual is finite and backpropagates cleanly
    int_pts = torch.rand((16, 5), dtype=torch.float32, requires_grad=True)
    res = model.pde_residual(int_pts, spec=ThermalProblemSpec(), create_graph=True)
    assert res.shape == (16, 1)
    assert torch.isfinite(res).all()
    loss = (res**2).mean()
    loss.backward()


def test_pinn_short_training_smoke() -> None:
    _, res = train_single_pinn(
        bc_mode="hard",
        device=torch.device("cpu"),
        hidden_dim=32,
        n_layers=3,
        n_collocation=128,
        n_boundary=32,
        epochs=15,
        nx_fd=21,
        ny_fd=21,
        seed=42,
    )
    assert res["scenarios"]["id_center"]["boundary_max_err_k"] == 0.0
    assert np.isfinite(res["scenarios"]["id_center"]["rel_l2_error_pct"])
