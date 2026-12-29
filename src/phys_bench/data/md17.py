"""Real MD17 DFT dataset downloader and energy-stratified ID/OOD split loader."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

# Exact CODATA thermochemical kcal/mol -> eV conversion
KCAL_MOL_TO_EV = 0.0433641153087705

MD17_URLS: dict[str, str] = {
    "uracil": "https://quantum-machine.org/gdml/data/npz/md17_uracil.npz",
    "aspirin": "https://quantum-machine.org/gdml/data/npz/md17_aspirin.npz",
    "ethanol": "https://quantum-machine.org/gdml/data/npz/md17_ethanol.npz",
}

ATOMIC_MASSES_AMU: dict[int, float] = {
    1: 1.00794,
    6: 12.0107,
    7: 14.0067,
    8: 15.9994,
}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_md17(molecule: str, data_dir: str | Path) -> Path:
    mol = molecule.lower()
    if mol not in MD17_URLS:
        raise ValueError(f"Unsupported MD17 molecule '{molecule}'. Supported: {sorted(MD17_URLS)}")
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"md17_{mol}.npz"
    if target.exists() and target.stat().st_size > 1_000_000:
        return target

    url = MD17_URLS[mol]
    tmp = target.with_suffix(".npz.tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (mlip-pinn-gpu-bench)"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as f:
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            f.write(buf)
    tmp.replace(target)
    return target


class MD17Dataset(Dataset):
    """PyTorch Dataset of real DFT molecular conformations (Å, eV, eV/Å)."""

    def __init__(
        self,
        positions: np.ndarray,
        energies_ev: np.ndarray,
        forces_ev_ang: np.ndarray,
        atomic_numbers: np.ndarray,
    ) -> None:
        self.R = torch.as_tensor(positions, dtype=torch.float32)
        self.E = torch.as_tensor(energies_ev, dtype=torch.float32)
        self.F = torch.as_tensor(forces_ev_ang, dtype=torch.float32)
        self.z = torch.as_tensor(atomic_numbers, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.R.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "R": self.R[idx],
            "E": self.E[idx],
            "F": self.F[idx],
            "z": self.z,
        }


@dataclass
class MD17SplitBundle:
    molecule: str
    n_total_frames: int
    n_atoms: int
    atomic_numbers: np.ndarray
    e_ref_ev: float
    energy_quantiles_ev: dict[str, float]
    train_full: MD17Dataset
    train_low_data: MD17Dataset
    val: MD17Dataset
    test_id: MD17Dataset
    test_ood_mild: MD17Dataset
    test_ood_extreme: MD17Dataset
    audit: dict[str, Any]


def load_md17_splits(
    npz_path: str | Path,
    molecule: str,
    *,
    n_train_full: int = 2000,
    n_train_low_data: int = 200,
    n_val: int = 400,
    n_test_id: int = 1000,
    n_test_ood_mild: int = 1000,
    n_test_ood_extreme: int = 500,
    id_quantile: float = 0.80,
    ood_mild_quantiles: tuple[float, float] = (0.80, 0.95),
    ood_extreme_quantile: float = 0.99,
    seed: int = 42,
) -> MD17SplitBundle:
    """Load MD17 DFT trajectories and construct leakage-free energy-stratified ID & OOD splits."""
    path = Path(npz_path)
    raw = np.load(path)
    z = np.asarray(raw["z"], dtype=np.int64)
    R = np.asarray(raw["R"], dtype=np.float64)  # (N_frames, N_atoms, 3) in Angstrom
    E = np.asarray(raw["E"], dtype=np.float64).reshape(-1) * KCAL_MOL_TO_EV  # eV
    F = np.asarray(raw["F"], dtype=np.float64) * KCAL_MOL_TO_EV  # eV/Angstrom

    n_total, n_atoms, _ = R.shape
    q_id = float(np.quantile(E, id_quantile))
    q_mild_lo = float(np.quantile(E, ood_mild_quantiles[0]))
    q_mild_hi = float(np.quantile(E, ood_mild_quantiles[1]))
    q_ext = float(np.quantile(E, ood_extreme_quantile))

    rng = np.random.default_rng(seed)

    id_pool = np.where(E <= q_id)[0]
    mild_pool = np.where((E > q_mild_lo) & (E <= q_mild_hi))[0]
    ext_pool = np.where(E >= q_ext)[0]

    rng.shuffle(id_pool)
    rng.shuffle(mild_pool)
    rng.shuffle(ext_pool)

    need_id = n_train_full + n_val + n_test_id
    if len(id_pool) < need_id:
        raise ValueError(f"ID pool has {len(id_pool)} frames, need {need_id}.")

    idx_train_full = id_pool[:n_train_full]
    idx_train_low = idx_train_full[: min(n_train_low_data, n_train_full)]
    idx_val = id_pool[n_train_full : n_train_full + n_val]
    idx_test_id = id_pool[n_train_full + n_val : need_id]
    idx_ood_mild = mild_pool[: min(n_test_ood_mild, len(mild_pool))]
    idx_ood_ext = ext_pool[: min(n_test_ood_extreme, len(ext_pool))]

    # Strict train-only energy reference offset (zero val/test leakage)
    e_ref = float(np.mean(E[idx_train_full]))
    E_shifted = E - e_ref

    def _make(idxs: np.ndarray) -> MD17Dataset:
        return MD17Dataset(R[idxs], E_shifted[idxs], F[idxs], z)

    def _force_rms(idxs: np.ndarray) -> float:
        return round(float(np.sqrt(np.mean(F[idxs] ** 2))), 4)

    def _energy_stats(idxs: np.ndarray) -> dict[str, float]:
        vals = E_shifted[idxs]
        return {
            "n": int(len(idxs)),
            "e_mean_mev": round(float(np.mean(vals) * 1000.0), 2),
            "e_std_mev": round(float(np.std(vals) * 1000.0), 2),
            "e_max_mev": round(float(np.max(vals) * 1000.0), 2),
            "force_rms_ev_ang": _force_rms(idxs),
        }

    audit = {
        "molecule": molecule,
        "npz_file": path.name,
        "file_size_mb": round(path.stat().st_size / (1024**2), 2),
        "n_total_frames": int(n_total),
        "n_atoms": int(n_atoms),
        "atomic_numbers": z.tolist(),
        "e_ref_ev": round(e_ref, 6),
        "quantiles_shifted_mev": {
            "p80_id_upper": round((q_id - e_ref) * 1000.0, 2),
            "p95_mild_upper": round((q_mild_hi - e_ref) * 1000.0, 2),
            "p99_extreme_lower": round((q_ext - e_ref) * 1000.0, 2),
        },
        "splits": {
            "train_full": _energy_stats(idx_train_full),
            "train_low_data": _energy_stats(idx_train_low),
            "val": _energy_stats(idx_val),
            "test_id": _energy_stats(idx_test_id),
            "test_ood_mild": _energy_stats(idx_ood_mild),
            "test_ood_extreme": _energy_stats(idx_ood_ext),
        },
    }

    return MD17SplitBundle(
        molecule=molecule,
        n_total_frames=int(n_total),
        n_atoms=int(n_atoms),
        atomic_numbers=z,
        e_ref_ev=e_ref,
        energy_quantiles_ev={"p80": q_id, "p95": q_mild_hi, "p99": q_ext},
        train_full=_make(idx_train_full),
        train_low_data=_make(idx_train_low),
        val=_make(idx_val),
        test_id=_make(idx_test_id),
        test_ood_mild=_make(idx_ood_mild),
        test_ood_extreme=_make(idx_ood_ext),
        audit=audit,
    )
