"""PyTorch training and transfer fine-tuning engine for EquivariantMLIP."""

from __future__ import annotations

import copy
import time
from typing import Any

import torch
import torch.nn.functional as F_nn
from torch.utils.data import DataLoader

from phys_bench.data.md17 import MD17Dataset
from phys_bench.models.mlip import EquivariantMLIP
from phys_bench.physics.ood import evaluate_mlip_split


def load_pretrained_backbone(
    target_model: EquivariantMLIP,
    pretrained_state: dict[str, torch.Tensor],
) -> int:
    """Copy compatible backbone & energy readout weights from pretrained model into target model."""
    own = target_model.state_dict()
    loaded = 0
    for k, v in pretrained_state.items():
        if k in own and own[k].shape == v.shape:
            own[k] = v.clone()
            loaded += 1
    target_model.load_state_dict(own)
    return loaded


def train_mlip_model(
    model: EquivariantMLIP,
    train_ds: MD17Dataset,
    val_ds: MD17Dataset,
    device: torch.device,
    *,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-6,
    energy_weight: float = 1.0,
    force_weight: float = 50.0,
    grad_clip_norm: float = 10.0,
    seed: int = 42,
    label: str = "mlip",
) -> tuple[EquivariantMLIP, dict[str, Any]]:
    """Train EquivariantMLIP with joint Energy+Force (or Energy-Only) loss and best-val checkpointing."""
    model = model.to(device)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.02)

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_val_metrics: dict[str, Any] = {}
    best_epoch = 0

    curve_epochs: list[int] = []
    curve_val_e: list[float] = []
    curve_val_f: list[float] = []

    t0 = time.perf_counter()
    eval_every = 1 if epochs <= 20 else 5

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            R = batch["R"].to(device)
            E_true = batch["E"].to(device)
            F_true = batch["F"].to(device)
            z = batch["z"][0].to(device)

            optimizer.zero_grad(set_to_none=True)
            need_forces = force_weight > 0.0
            E_pred, F_pred = model(
                R,
                z,
                compute_forces=need_forces,
                create_graph=(need_forces and model.force_mode == "conservative"),
            )
            loss_e = F_nn.mse_loss(E_pred, E_true)
            if need_forces and F_pred is not None:
                loss_f = F_nn.mse_loss(F_pred, F_true)
                loss = energy_weight * loss_e + force_weight * loss_f
            else:
                loss = energy_weight * loss_e

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        if (ep % eval_every == 0) or (ep == epochs) or (ep == 1):
            val_m = evaluate_mlip_split(model, val_ds, device, batch_size=max(batch_size, 64))
            # Selection score reflects training objective (energy-only selects by E MAE; joint selects by E + 5*F)
            score = (
                val_m["energy_mae_mev"]
                if force_weight <= 0.0
                else val_m["energy_mae_mev"] + 5.0 * val_m["force_mae_mev_ang"]
            )
            curve_epochs.append(ep)
            curve_val_e.append(val_m["energy_mae_mev"])
            curve_val_f.append(val_m["force_mae_mev_ang"])
            if score < best_score:
                best_score = score
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())
                best_val_metrics = val_m

    train_seconds = round(time.perf_counter() - t0, 2)
    model.load_state_dict(best_state)
    model.eval()

    history = {
        "label": label,
        "force_mode": model.force_mode,
        "n_params": model.count_parameters(),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "epochs": int(epochs),
        "lr": float(lr),
        "energy_weight": float(energy_weight),
        "force_weight": float(force_weight),
        "train_seconds": train_seconds,
        "best_epoch": int(best_epoch),
        "best_val": best_val_metrics,
        "val_curve": {
            "epochs": curve_epochs,
            "val_energy_mae_mev": curve_val_e,
            "val_force_mae_mev_ang": curve_val_f,
        },
    }
    return model, history
