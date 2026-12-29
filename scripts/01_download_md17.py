#!/usr/bin/env python3
"""Download and audit real MD17 DFT datasets (Uracil & Aspirin) from quantum-machine.org."""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from phys_bench.data.md17 import download_md17, load_md17_splits
from phys_bench.utils import save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p3_l4_bench.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    data_dir = Path(cfg["data_dir"])
    mcfg = cfg["mlip"]
    audits = {}

    for mol in (mcfg["pretrain_molecule"], mcfg["target_molecule"]):
        p = download_md17(mol, data_dir)
        print(f"[MD17] Downloaded/verified {mol}: {p} ({p.stat().st_size / 1024**2:.2f} MB)")
        if mol == mcfg["pretrain_molecule"]:
            b = load_md17_splits(
                p,
                mol,
                n_train_full=mcfg["uracil_pretrain_train"],
                n_train_low_data=200,
                n_val=mcfg["uracil_pretrain_val"],
                n_test_id=500,
                n_test_ood_mild=500,
                n_test_ood_extreme=200,
                id_quantile=mcfg["id_energy_quantile"],
                ood_mild_quantiles=tuple(mcfg["ood_mild_quantiles"]),
                ood_extreme_quantile=mcfg["ood_extreme_quantile"],
                seed=cfg["seed"],
            )
        else:
            b = load_md17_splits(
                p,
                mol,
                n_train_full=mcfg["aspirin_full_train"],
                n_train_low_data=mcfg["aspirin_low_data_train"],
                n_val=mcfg["aspirin_val"],
                n_test_id=mcfg["aspirin_test_id"],
                n_test_ood_mild=mcfg["aspirin_test_ood_mild"],
                n_test_ood_extreme=mcfg["aspirin_test_ood_extreme"],
                id_quantile=mcfg["id_energy_quantile"],
                ood_mild_quantiles=tuple(mcfg["ood_mild_quantiles"]),
                ood_extreme_quantile=mcfg["ood_extreme_quantile"],
                seed=cfg["seed"],
            )
        audits[mol] = b.audit
        print(f"  -> {mol}: {b.n_total_frames:,} frames, {b.n_atoms} atoms, e_ref={b.e_ref_ev:.4f} eV")

    out_path = Path(cfg["reports_dir"]) / "metrics" / "md17_data_audit.json"
    save_json(audits, out_path)
    print(f"[MD17] Saved data audit -> {out_path}")


if __name__ == "__main__":
    main()
