"""2D Semiconductor Silicon-Die Parametric Thermal PINN (Soft-BC vs Hard-BC) + Exact Sparse FD Solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn as nn


@dataclass(frozen=True)
class ThermalProblemSpec:
    """Normalized 2D silicon die [0,1]^2 steady-state thermal conduction with Gaussian hotspot.

    Governing PDE (dimensionless space x,y in [0,1], temperature rise u = T - T_sink in Kelvin):
        -Laplacian(u) = Q_norm(x, y; cx, cy, power_scale)
    where Q_norm = (L^2 / k_si) * Q_phys, scaled so nominal peak delta-T is ~35–50 K at power_scale=1.0,
    and u = 0 on all 4 die perimeter boundaries (package heat-sink Dirichlet BC).
    """

    k_si_w_mk: float = 148.0
    t_sink_k: float = 300.0
    sigma: float = 0.10
    q0_k_per_unit2: float = 1500.0


def heat_source_numpy(
    x: np.ndarray,
    y: np.ndarray,
    cx: float,
    cy: float,
    power_scale: float,
    spec: ThermalProblemSpec = ThermalProblemSpec(),
) -> np.ndarray:
    r2 = (x - cx) ** 2 + (y - cy) ** 2
    return power_scale * spec.q0_k_per_unit2 * np.exp(-r2 / (2.0 * spec.sigma**2))


def heat_source_torch(
    xy_param: torch.Tensor,
    spec: ThermalProblemSpec = ThermalProblemSpec(),
) -> torch.Tensor:
    """xy_param: (B, 5) = [x, y, cx, cy, power_scale]. Returns Q_norm (B, 1)."""
    x = xy_param[:, 0:1]
    y = xy_param[:, 1:2]
    cx = xy_param[:, 2:3]
    cy = xy_param[:, 3:4]
    p = xy_param[:, 4:5]
    r2 = (x - cx) ** 2 + (y - cy) ** 2
    return p * spec.q0_k_per_unit2 * torch.exp(-r2 / (2.0 * spec.sigma**2))


def solve_2d_thermal_fd(
    cx: float,
    cy: float,
    power_scale: float,
    *,
    nx: int = 81,
    ny: int = 81,
    spec: ThermalProblemSpec = ThermalProblemSpec(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2nd-order 5-point sparse finite-difference solver for -Laplacian(u) = Q, u|_dOmega = 0."""
    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    ix = nx - 2
    iy = ny - 2
    n_int = ix * iy
    ex = np.ones(ix)
    ey = np.ones(iy)
    Tx = sp.diags([-ex, 2.0 * ex, -ex], [-1, 0, 1], shape=(ix, ix)) / (dx * dx)
    Ty = sp.diags([-ey, 2.0 * ey, -ey], [-1, 0, 1], shape=(iy, iy)) / (dy * dy)
    A = sp.kron(Tx, sp.eye(iy), format="csc") + sp.kron(sp.eye(ix), Ty, format="csc")

    rhs = heat_source_numpy(X[1:-1, 1:-1], Y[1:-1, 1:-1], cx, cy, power_scale, spec).reshape(-1)
    u_int = spla.spsolve(A, rhs).reshape(ix, iy)

    u = np.zeros((nx, ny), dtype=np.float64)
    u[1:-1, 1:-1] = u_int
    return X, Y, u


class SemiconductorThermalPINN(nn.Module):
    """Parametric 2D Semiconductor Thermal PINN supporting Soft-BC vs exact Hard-BC ansatz."""

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        n_layers: int = 5,
        bc_mode: Literal["soft", "hard"] = "hard",
        u_scale: float = 40.0,
    ) -> None:
        super().__init__()
        self.bc_mode = bc_mode
        self.u_scale = float(u_scale)
        layers: list[nn.Module] = [nn.Linear(5, hidden_dim), nn.Tanh()]
        for _ in range(n_layers - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

        # Xavier initialization for smooth Tanh PDE derivatives
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xy_param: torch.Tensor) -> torch.Tensor:
        """Predict temperature rise u = T - T_sink (K) for input (B, 5) = [x, y, cx, cy, p_scale]."""
        raw = self.u_scale * self.net(xy_param)
        if self.bc_mode == "hard":
            x = xy_param[:, 0:1]
            y = xy_param[:, 1:2]
            # Exact distance ansatz vanishing on all 4 Dirichlet die edges (normalized peak = 1 at center)
            envelope = 16.0 * x * (1.0 - x) * y * (1.0 - y)
            return envelope * raw
        return raw

    def pde_residual(
        self,
        xy_param: torch.Tensor,
        spec: ThermalProblemSpec = ThermalProblemSpec(),
        *,
        create_graph: bool = True,
    ) -> torch.Tensor:
        """Compute -Laplacian(u) - Q(x,y; cx,cy,p) via exact second-order PyTorch autograd."""
        inp = xy_param if xy_param.requires_grad else xy_param.detach().requires_grad_(True)
        u = self.forward(inp)
        grads = torch.autograd.grad(
            u.sum(),
            inp,
            create_graph=True,
            retain_graph=True,
        )[0]
        du_dx = grads[:, 0:1]
        du_dy = grads[:, 1:2]
        d2u_dx2 = torch.autograd.grad(
            du_dx.sum(),
            inp,
            create_graph=create_graph,
            retain_graph=True,
        )[0][:, 0:1]
        d2u_dy2 = torch.autograd.grad(
            du_dy.sum(),
            inp,
            create_graph=create_graph,
            retain_graph=create_graph,
        )[0][:, 1:2]
        q = heat_source_torch(inp, spec)
        return -(d2u_dx2 + d2u_dy2) - q

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))
