"""Unit tests verifying SE(3) equivariance, Newton's 3rd Law, conservative curl-free forces, and NVE Verlet MD."""

from __future__ import annotations

import numpy as np
import torch

from phys_bench.data.md17 import MD17Dataset
from phys_bench.models.mlip import EquivariantMLIP
from phys_bench.physics.conservation import audit_physics_conservation, run_nve_verlet_md
from phys_bench.utils import set_global_seed


def _synthetic_water_dataset(n_frames: int = 8) -> MD17Dataset:
    rng = np.random.default_rng(7)
    base = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=np.float32)
    R = base[None, :, :] + rng.normal(0.0, 0.06, size=(n_frames, 3, 3)).astype(np.float32)
    E = np.zeros((n_frames,), dtype=np.float32)
    F = np.zeros_like(R)
    z = np.array([8, 1, 1], dtype=np.int64)
    return MD17Dataset(R, E, F, z)


def test_conservative_mlip_exact_physics_invariants() -> None:
    set_global_seed(42)
    ds = _synthetic_water_dataset(8)
    model = EquivariantMLIP(hidden_dim=32, n_rbf=12, n_interactions=2, cutoff=4.5, force_mode="conservative")
    audit = audit_physics_conservation(
        model, ds, torch.device("cpu"), n_samples=4, fd_eps_ang=1e-3, curl_delta_ang=0.04, curl_steps_per_edge=12
    )
    # Exact SE(3) invariance & equivariance (FP32 tolerance)
    assert audit["se3_energy_invariance_max_mev"] < 1e-2
    assert audit["se3_force_equivariance_mean_mev_ang"] < 1e-2
    # Exact Newton's 3rd Law (translational invariance of E => sum_i F_i == 0)
    assert audit["newton_3rd_law_net_force_max_mev_ang"] < 1e-2
    # Autograd F == -dE/dR matches numerical finite difference tightly
    assert audit["fd_energy_force_mae_mev_ang"] < 0.5
    # Conservative vector field has near-zero closed-loop work oint F.dr == 0
    assert audit["curl_closed_loop_work_max_mev"] < 0.05


def test_direct_force_mlip_equivariant_but_non_conservative() -> None:
    set_global_seed(42)
    ds = _synthetic_water_dataset(8)
    model = EquivariantMLIP(hidden_dim=32, n_rbf=12, n_interactions=2, cutoff=4.5, force_mode="direct")
    audit = audit_physics_conservation(
        model, ds, torch.device("cpu"), n_samples=4, fd_eps_ang=1e-3, curl_delta_ang=0.04, curl_steps_per_edge=12
    )
    # Still SE(3) equivariant by vector construction!
    assert audit["se3_energy_invariance_max_mev"] < 1e-2
    assert audit["se3_force_equivariance_mean_mev_ang"] < 1e-2
    # But NOT consistent with -grad E (independent head)
    assert audit["fd_energy_force_mae_mev_ang"] > 1.0


def test_nve_verlet_md_runs_and_conserves_energy_on_smooth_potential() -> None:
    set_global_seed(42)
    ds = _synthetic_water_dataset(4)
    model = EquivariantMLIP(hidden_dim=24, n_rbf=8, n_interactions=2, cutoff=4.5, force_mode="conservative")
    # Small weights -> gentle smooth potential so short NVE trajectory stays tightly conserved
    with torch.no_grad():
        for p in model.energy_head.parameters():
            p.mul_(0.05)
    nve = run_nve_verlet_md(
        model, ds.R[0], ds.z, torch.device("cpu"), n_steps=25, dt_fs=0.25, init_temp_k=100.0, seed=42
    )
    assert not nve["exploded"]
    assert nve["n_steps_completed"] == 25
    assert nve["max_abs_drift_mev_per_atom"] < 1.0
