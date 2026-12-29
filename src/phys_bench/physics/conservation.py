"""Deterministic physical conservation audits and NVE Velocity-Verlet molecular dynamics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from phys_bench.data.md17 import ATOMIC_MASSES_AMU, MD17Dataset
from phys_bench.models.mlip import EquivariantMLIP

# Exact CODATA unit constants for (Angstrom, eV, amu, fs)
EV_PER_AMU_ANG_TO_ANG_PER_FS2 = 0.009648533212331001
KB_EV_PER_K = 8.617333262e-5


def _random_so3_matrix(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q.astype(np.float32)


def audit_physics_conservation(
    model: EquivariantMLIP,
    dataset: MD17Dataset,
    device: torch.device,
    *,
    n_samples: int = 16,
    fd_eps_ang: float = 1e-3,
    curl_delta_ang: float = 0.04,
    curl_steps_per_edge: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit SE(3) equivariance, Newton's 3rd Law, E-F finite-difference consistency, and curl path work."""
    model.eval()
    rng = np.random.default_rng(seed)
    n = min(n_samples, len(dataset))
    idxs = rng.choice(len(dataset), size=n, replace=False)

    R_batch = dataset.R[idxs].to(device)  # (n, N, 3)
    z = dataset.z.to(device)

    # 1. Baseline E, F + Newton's 3rd law residual ||sum_i F_i||
    E0, F0 = model(R_batch, z, compute_forces=True, create_graph=False)
    assert F0 is not None
    net_f = torch.linalg.norm(F0.sum(dim=1), dim=-1) * 1000.0  # meV/Ang

    # 2. SE(3) Translational + Rotational Equivariance
    se3_e_errs: list[float] = []
    se3_f_errs: list[float] = []
    for k in range(n):
        Q = torch.as_tensor(_random_so3_matrix(rng), device=device, dtype=torch.float32)
        t = torch.as_tensor(rng.uniform(-5.0, 5.0, size=(1, 3)), device=device, dtype=torch.float32)
        Rk = R_batch[k : k + 1]
        Rk_rot = Rk @ Q.T + t.unsqueeze(0)
        Ek_rot, Fk_rot = model(Rk_rot, z, compute_forces=True, create_graph=False)
        assert Fk_rot is not None
        Fk_expected = F0[k : k + 1] @ Q.T
        se3_e_errs.append(float(torch.abs(Ek_rot - E0[k : k + 1]).item() * 1000.0))
        se3_f_errs.append(float(torch.abs(Fk_rot - Fk_expected).mean().item() * 1000.0))

    # 3. Energy-Force Finite-Difference Consistency: compare predicted F vs -dE/dR
    fd_errs_mev_ang: list[float] = []
    n_atoms = int(R_batch.shape[1])
    for k in range(min(n, 8)):
        atom_ids = rng.choice(n_atoms, size=min(4, n_atoms), replace=False)
        for a in atom_ids:
            for c in range(3):
                Rp = R_batch[k : k + 1].clone()
                Rm = R_batch[k : k + 1].clone()
                Rp[0, a, c] += fd_eps_ang
                Rm[0, a, c] -= fd_eps_ang
                with torch.no_grad():
                    Ep, _ = model(Rp, z, compute_forces=False)
                    Em, _ = model(Rm, z, compute_forces=False)
                f_fd = -float((Ep - Em).item()) / (2.0 * fd_eps_ang)
                f_pred = float(F0[k, a, c].item())
                fd_errs_mev_ang.append(abs(f_pred - f_fd) * 1000.0)

    # 4. Closed-loop work integral W = oint F_0 . dr around a square in (x, y) plane of side curl_delta_ang
    # For a conservative force field F = -grad E, W == 0 exactly (up to numerical quadrature error).
    loop_works_mev: list[float] = []
    m = curl_steps_per_edge
    d = curl_delta_ang
    t_edge = np.linspace(0.0, d, m + 1)
    # 4 edges of closed square: (0,0)->(d,0)->(d,d)->(0,d)->(0,0)
    xs = np.concatenate([t_edge[:-1], np.full(m, d), t_edge[::-1][:-1], np.zeros(m), [0.0]])
    ys = np.concatenate([np.zeros(m), t_edge[:-1], np.full(m, d), t_edge[::-1][:-1], [0.0]])
    path_xy = np.stack([xs, ys], axis=-1).astype(np.float32)  # (4m+1, 2)
    dr_xy = np.diff(path_xy, axis=0)  # (4m, 2)
    n_pts = path_xy.shape[0]

    for k in range(min(n, 8)):
        R_loop = R_batch[k : k + 1].repeat(n_pts, 1, 1)
        R_loop[:, 0, 0] += torch.as_tensor(path_xy[:, 0], device=device)
        R_loop[:, 0, 1] += torch.as_tensor(path_xy[:, 1], device=device)
        _, F_loop = model(R_loop, z, compute_forces=True, create_graph=False)
        assert F_loop is not None
        F0_xy = F_loop[:, 0, :2].detach().cpu().numpy()  # (4m+1, 2)
        # Trapezoidal line integral along closed square
        F_mid = 0.5 * (F0_xy[:-1] + F0_xy[1:])
        work_ev = float(np.sum(F_mid * dr_xy))
        loop_works_mev.append(abs(work_ev) * 1000.0)

    return {
        "force_mode": model.force_mode,
        "n_audited": int(n),
        "se3_energy_invariance_mean_mev": round(float(np.mean(se3_e_errs)), 6),
        "se3_energy_invariance_max_mev": round(float(np.max(se3_e_errs)), 6),
        "se3_force_equivariance_mean_mev_ang": round(float(np.mean(se3_f_errs)), 6),
        "newton_3rd_law_net_force_mean_mev_ang": round(float(net_f.mean().item()), 6),
        "newton_3rd_law_net_force_max_mev_ang": round(float(net_f.max().item()), 6),
        "fd_energy_force_mae_mev_ang": round(float(np.mean(fd_errs_mev_ang)), 4),
        "fd_energy_force_max_mev_ang": round(float(np.max(fd_errs_mev_ang)), 4),
        "curl_closed_loop_work_mean_mev": round(float(np.mean(loop_works_mev)), 6),
        "curl_closed_loop_work_max_mev": round(float(np.max(loop_works_mev)), 6),
    }


def run_nve_verlet_md(
    model: EquivariantMLIP,
    r0: torch.Tensor,
    z: torch.Tensor,
    device: torch.device,
    *,
    n_steps: int = 500,
    dt_fs: float = 0.5,
    init_temp_k: float = 300.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run microcanonical (NVE) Velocity-Verlet molecular dynamics to test total energy conservation."""
    model.eval()
    rng = np.random.default_rng(seed)

    z_np = z.detach().cpu().numpy()
    masses = np.array([ATOMIC_MASSES_AMU[int(zi)] for zi in z_np], dtype=np.float64)  # (N,)
    n_atoms = len(masses)
    dof = max(3 * n_atoms - 3, 1)

    R = r0.detach().cpu().numpy().astype(np.float64).copy()  # (N, 3)
    R_eq = R.copy()

    # Maxwell-Boltzmann initial velocities at init_temp_k with zero COM momentum
    sigma_v = np.sqrt(KB_EV_PER_K * init_temp_k * EV_PER_AMU_ANG_TO_ANG_PER_FS2 / masses)[:, None]
    V = rng.normal(0.0, 1.0, size=(n_atoms, 3)) * sigma_v
    com_v = np.sum(masses[:, None] * V, axis=0) / np.sum(masses)
    V -= com_v[None, :]
    # Exact temperature rescale
    ke0 = 0.5 * np.sum(masses[:, None] * (V**2)) / EV_PER_AMU_ANG_TO_ANG_PER_FS2
    t0 = 2.0 * ke0 / (dof * KB_EV_PER_K)
    if t0 > 0:
        V *= np.sqrt(init_temp_k / t0)

    z_dev = z.to(device)

    def _eval_ef(R_np: np.ndarray) -> tuple[float, np.ndarray]:
        R_t = torch.as_tensor(R_np[None, :, :], dtype=torch.float32, device=device)
        E_t, F_t = model(R_t, z_dev, compute_forces=True, create_graph=False)
        assert F_t is not None
        return float(E_t[0].item()), F_t[0].detach().cpu().numpy().astype(np.float64)

    e_pot, F = _eval_ef(R)
    acc = (F / masses[:, None]) * EV_PER_AMU_ANG_TO_ANG_PER_FS2

    times_fs: list[float] = []
    e_pots: list[float] = []
    e_kins: list[float] = []
    e_tots: list[float] = []
    temps_k: list[float] = []
    max_disps: list[float] = []

    e_kin = 0.5 * float(np.sum(masses[:, None] * (V**2))) / EV_PER_AMU_ANG_TO_ANG_PER_FS2
    e_tot_init = e_pot + e_kin
    exploded = False
    explode_step: int | None = None

    for step in range(n_steps + 1):
        t_cur = step * dt_fs
        e_kin = 0.5 * float(np.sum(masses[:, None] * (V**2))) / EV_PER_AMU_ANG_TO_ANG_PER_FS2
        e_tot = e_pot + e_kin
        temp = 2.0 * e_kin / (dof * KB_EV_PER_K)
        disp = float(np.max(np.linalg.norm(R - R_eq, axis=-1)))

        times_fs.append(round(t_cur, 2))
        e_pots.append(round(e_pot, 6))
        e_kins.append(round(e_kin, 6))
        e_tots.append(round(e_tot, 6))
        temps_k.append(round(temp, 2))
        max_disps.append(round(disp, 4))

        if (not np.isfinite(e_tot)) or abs(e_tot - e_tot_init) > 5.0 or disp > 10.0:
            exploded = True
            explode_step = step
            break

        if step == n_steps:
            break

        # Velocity-Verlet symplectic step
        V_half = V + 0.5 * dt_fs * acc
        R = R + dt_fs * V_half
        e_pot, F_new = _eval_ef(R)
        acc_new = (F_new / masses[:, None]) * EV_PER_AMU_ANG_TO_ANG_PER_FS2
        V = V_half + 0.5 * dt_fs * acc_new
        acc = acc_new

    etot_arr = np.asarray(e_tots, dtype=np.float64)
    delta_e_mev_atom = (etot_arr - etot_arr[0]) * 1000.0 / n_atoms
    t_arr_ps = np.asarray(times_fs, dtype=np.float64) / 1000.0
    slope = float(np.polyfit(t_arr_ps, delta_e_mev_atom, 1)[0]) if len(t_arr_ps) >= 3 else 0.0

    # Downsample trajectory for compact JSON storage (every 5 steps + final step)
    keep = list(range(0, len(times_fs), 5))
    if keep[-1] != len(times_fs) - 1:
        keep.append(len(times_fs) - 1)

    return {
        "force_mode": model.force_mode,
        "n_steps_requested": int(n_steps),
        "n_steps_completed": int(len(times_fs) - 1),
        "dt_fs": float(dt_fs),
        "init_temp_k": float(init_temp_k),
        "exploded": bool(exploded),
        "explode_step": explode_step,
        "final_abs_drift_mev_per_atom": round(float(abs(delta_e_mev_atom[-1])), 4),
        "max_abs_drift_mev_per_atom": round(float(np.max(np.abs(delta_e_mev_atom))), 4),
        "energy_std_mev_per_atom": round(float(np.std(delta_e_mev_atom)), 4),
        "drift_slope_mev_per_atom_per_ps": round(slope, 4),
        "mean_temp_k": round(float(np.mean(temps_k)), 2),
        "max_atom_disp_ang": round(float(np.max(max_disps)), 4),
        "trajectory": {
            "time_fs": [times_fs[i] for i in keep],
            "delta_e_tot_mev_per_atom": [round(float(delta_e_mev_atom[i]), 5) for i in keep],
            "temp_k": [temps_k[i] for i in keep],
        },
    }
