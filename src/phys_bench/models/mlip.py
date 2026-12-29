"""Pure-PyTorch SE(3)-Equivariant Message-Passing MLIP (Conservative Autograd vs Direct-Force Head)."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn


class SmoothPolynomialCutoff(nn.Module):
    """C^2-smooth polynomial cutoff envelope f(r_cut) = f'(r_cut) = f''(r_cut) = 0."""

    def __init__(self, cutoff: float = 5.0) -> None:
        super().__init__()
        self.cutoff = float(cutoff)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        u = torch.clamp(dist / self.cutoff, min=0.0, max=1.0)
        envelope = 1.0 - 6.0 * (u**5) + 15.0 * (u**4) - 10.0 * (u**3)
        return envelope * (dist < self.cutoff).to(dist.dtype)


class RadialBesselBasis(nn.Module):
    """Learnable frequency spherical Bessel radial basis modulated by C^2 smooth cutoff."""

    def __init__(self, n_rbf: int = 24, cutoff: float = 5.0) -> None:
        super().__init__()
        self.n_rbf = int(n_rbf)
        self.cutoff = float(cutoff)
        freqs = torch.arange(1, n_rbf + 1, dtype=torch.float32) * math.pi
        self.frequencies = nn.Parameter(freqs)
        self.envelope = SmoothPolynomialCutoff(cutoff)
        self.norm = math.sqrt(2.0 / cutoff)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        # dist: (B, N, N), safe denominator via clamp
        safe_d = torch.clamp(dist, min=1e-4)
        scaled = safe_d.unsqueeze(-1) * (self.frequencies / self.cutoff)
        rbf = self.norm * torch.sin(scaled) / safe_d.unsqueeze(-1)
        env = self.envelope(dist).unsqueeze(-1)
        return rbf * env


class EquivariantInteractionBlock(nn.Module):
    """PaiNN-style SE(3)-equivariant scalar + 3D vector message passing & gated update."""

    def __init__(self, hidden_dim: int, n_rbf: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.phi_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )
        self.rbf_filter = nn.Linear(n_rbf, 3 * hidden_dim)

        # Equivariant atom-wise update (channel-wise mixing preserves SO(3) equivariance)
        self.u_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

    def forward(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        rbf: torch.Tensor,
        r_hat: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            s: (B, N, D) invariant scalar features
            v: (B, N, 3, D) equivariant vector features
            rbf: (B, N, N, K) smooth radial basis
            r_hat: (B, N, N, 3) unit displacement vectors (R_i - R_j) / ||R_i - R_j||
            pair_mask: (B, N, N) float mask (0 on diagonal and beyond cutoff)
        """
        D = self.hidden_dim
        # 1. Message phase (dense batched pairwise contraction -> zero graph breaks for torch.compile)
        phi = self.phi_net(s)  # (B, N, 3D)
        w = self.rbf_filter(rbf) * pair_mask.unsqueeze(-1)  # (B, N, N, 3D)
        # Weight neighbor j messages toward center i: phi_j is (B, 1, N, 3D)
        msg = phi.unsqueeze(1) * w  # (B, N, N, 3D)
        m_s, m_vv, m_vs = torch.split(msg, D, dim=-1)

        ds = m_s.sum(dim=2)  # (B, N, D)
        # Equivariant vector message: sum_j [ v_j * m_vv_ij + r_hat_ij * m_vs_ij ]
        dv_from_v = torch.einsum("bjcd,bijd->bicd", v, m_vv)
        dv_from_r = torch.einsum("bijc,bijd->bicd", r_hat, m_vs)
        s = s + ds
        v = v + dv_from_v + dv_from_r

        # 2. Equivariant update phase (channel mixing along last dim D commutes with 3D rotations)
        u_v = self.u_proj(v)  # (B, N, 3, D)
        v_v = self.v_proj(v)  # (B, N, 3, D)
        # Smooth norm sqrt(||v_v||^2 + eps) for exact C^infty differentiability at v=0
        v_norm = torch.sqrt((v_v * v_v).sum(dim=2) + 1e-8)  # (B, N, D)
        v_dot = (u_v * v_v).sum(dim=2)  # (B, N, D)

        upd = self.update_mlp(torch.cat([s, v_norm], dim=-1))
        a_ss, a_sv, a_vv = torch.split(upd, D, dim=-1)

        s = s + a_ss + a_sv * v_dot
        v = v + a_vv.unsqueeze(2) * u_v
        return s, v


class EquivariantMLIP(nn.Module):
    """SE(3)-equivariant neural interatomic potential supporting conservative or direct force prediction."""

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        n_rbf: int = 24,
        n_interactions: int = 3,
        cutoff: float = 5.0,
        max_z: int = 16,
        force_mode: Literal["conservative", "direct"] = "conservative",
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_rbf = int(n_rbf)
        self.n_interactions = int(n_interactions)
        self.cutoff = float(cutoff)
        self.force_mode = force_mode

        self.atom_emb = nn.Embedding(max_z, hidden_dim)
        self.rbf = RadialBesselBasis(n_rbf=n_rbf, cutoff=cutoff)
        self.interactions = nn.ModuleList(
            [EquivariantInteractionBlock(hidden_dim, n_rbf) for _ in range(n_interactions)]
        )
        self.energy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Direct equivariant force head (only used when force_mode == "direct")
        self.direct_force_head = nn.Linear(hidden_dim, 1, bias=False)

    def encode(self, R: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-atom invariant scalars s (B,N,D) and equivariant vectors v (B,N,3,D)."""
        B, N, _ = R.shape
        if z.ndim == 1:
            z_batch = z.unsqueeze(0).expand(B, N)
        else:
            z_batch = z

        # Pairwise vectors R_i - R_j -> shape (B, N, N, 3)
        diff = R.unsqueeze(2) - R.unsqueeze(1)
        sq_dist = (diff * diff).sum(dim=-1)  # (B, N, N)
        eye = torch.eye(N, device=R.device, dtype=torch.bool).unsqueeze(0)
        # Safe sqrt away from zero on diagonal
        dist = torch.sqrt(torch.where(eye, torch.ones_like(sq_dist), sq_dist) + 1e-12)
        pair_mask = ((~eye) & (dist < self.cutoff)).to(R.dtype)
        r_hat = diff / dist.unsqueeze(-1)
        r_hat = r_hat * pair_mask.unsqueeze(-1)

        rbf_feat = self.rbf(dist) * pair_mask.unsqueeze(-1)
        s = self.atom_emb(z_batch)
        v = torch.zeros((B, N, 3, self.hidden_dim), device=R.device, dtype=s.dtype)

        for block in self.interactions:
            s, v = block(s, v, rbf_feat, r_hat, pair_mask)
        return s, v

    def predict_energy_and_direct(self, R: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s, v = self.encode(R, z)
        e_atoms = self.energy_head(s).squeeze(-1)  # (B, N)
        energy = e_atoms.sum(dim=-1)  # (B,)
        direct_f = self.direct_force_head(v).squeeze(-1)  # (B, N, 3)
        return energy, direct_f

    def forward(
        self,
        R: torch.Tensor,
        z: torch.Tensor,
        *,
        compute_forces: bool = True,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.force_mode == "direct":
            energy, direct_f = self.predict_energy_and_direct(R, z)
            return energy, (direct_f if compute_forces else None)

        if not compute_forces:
            energy, _ = self.predict_energy_and_direct(R, z)
            return energy, None

        R_in = R if R.requires_grad else R.detach().requires_grad_(True)
        energy, _ = self.predict_energy_and_direct(R_in, z)
        grad_r = torch.autograd.grad(
            outputs=energy.sum(),
            inputs=R_in,
            create_graph=create_graph,
            retain_graph=create_graph,
        )[0]
        forces = -grad_r
        return energy, forces

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))
