"""Synchronized CUDA latency, throughput, peak VRAM, and precision-drift benchmarks (FP32 / BF16 / torch.compile)."""

from __future__ import annotations

import copy
import time
from contextlib import nullcontext
from typing import Any, Callable

import numpy as np
import torch

from phys_bench.models.mlip import EquivariantMLIP
from phys_bench.models.thermal_pinn import SemiconductorThermalPINN


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_callable(
    fn: Callable[[], Any],
    device: torch.device,
    *,
    warmup_iters: int = 10,
    bench_iters: int = 35,
) -> tuple[dict[str, Any], Any]:
    """Time a callable accurately using CUDA events (or perf_counter on CPU) + peak VRAM."""
    t_compile0 = time.perf_counter()
    first_out = fn()
    _sync(device)
    first_call_s = time.perf_counter() - t_compile0

    for _ in range(max(warmup_iters - 1, 1)):
        _ = fn()
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    latencies_ms: list[float] = []
    if device.type == "cuda":
        for _ in range(bench_iters):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            _ = fn()
            end_ev.record()
            torch.cuda.synchronize(device)
            latencies_ms.append(float(start_ev.elapsed_time(end_ev)))
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2))
    else:
        for _ in range(bench_iters):
            t0 = time.perf_counter()
            _ = fn()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_vram_mb = 0.0

    arr = np.asarray(latencies_ms, dtype=np.float64)
    stats = {
        "status": "ok",
        "first_call_s": round(float(first_call_s), 3),
        "latency_median_ms": round(float(np.median(arr)), 4),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 4),
        "latency_mean_ms": round(float(np.mean(arr)), 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }
    return stats, first_out


def benchmark_mlip_inference(
    conservative_model: EquivariantMLIP,
    direct_model: EquivariantMLIP,
    sample_R: torch.Tensor,
    sample_z: torch.Tensor,
    device: torch.device,
    *,
    batch_sizes: list[int] | None = None,
    warmup_iters: int = 12,
    bench_iters: int = 40,
) -> dict[str, Any]:
    """Benchmark FP32 vs BF16 vs torch.compile for Conservative (autograd F) and Direct-Force MLIP."""
    bsizes = batch_sizes or [1, 16, 64, 256]
    n_atoms = int(sample_R.shape[0])
    use_cuda = device.type == "cuda"
    bf16_ok = use_cuda and torch.cuda.is_bf16_supported()

    modes = ["fp32_eager"]
    if bf16_ok:
        modes.append("bf16_amp_eager")
    if use_cuda and hasattr(torch, "compile"):
        modes.append("fp32_compile")
        if bf16_ok:
            modes.append("bf16_amp_compile")

    out: dict[str, Any] = {"n_atoms": n_atoms, "batch_sizes": bsizes, "modes": modes, "models": {}}

    for tag, base_model in [("conservative_autograd", conservative_model), ("direct_force_head", direct_model)]:
        base_model = copy.deepcopy(base_model).to(device).eval()
        model_rows: dict[str, dict[str, Any]] = {}

        # Precompute compiled inner energy/direct module once (outside batch loop where possible)
        compiled_core: Any = None
        compile_init_err: str | None = None
        if any("compile" in m for m in modes):
            try:
                # Compile the pure forward core `predict_energy_and_direct` so autograd wraps cleanly
                compiled_core = torch.compile(base_model.predict_energy_and_direct, mode="default")
            except Exception as exc:
                compile_init_err = f"{type(exc).__name__}: {exc}"

        for B in bsizes:
            # Tile single real conformation with tiny deterministic jitter so batch is non-trivial
            rng = torch.Generator(device="cpu").manual_seed(100 + B)
            jitter = torch.randn((B, n_atoms, 3), generator=rng) * 0.02
            R_b = (sample_R.detach().cpu().unsqueeze(0) + jitter).to(device=device, dtype=torch.float32)
            z_b = sample_z.detach().to(device=device)

            # Reference FP32 Eager outputs for numerical drift audit
            ref_e: torch.Tensor | None = None
            ref_f: torch.Tensor | None = None
            b_results: dict[str, Any] = {}

            for mode in modes:
                is_bf16 = "bf16" in mode
                is_compile = "compile" in mode

                if is_compile and compiled_core is None:
                    b_results[mode] = {"status": "compile_error", "error": compile_init_err}
                    continue

                amp_ctx = (
                    (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16))
                    if is_bf16
                    else nullcontext
                )
                core_fn = compiled_core if is_compile else base_model.predict_energy_and_direct

                def _run_step() -> tuple[torch.Tensor, torch.Tensor]:
                    if tag == "direct_force_head":
                        with torch.no_grad(), amp_ctx():
                            e_pred, f_pred = core_fn(R_b, z_b)
                        return e_pred.float(), f_pred.float()
                    # Conservative autograd forces: backward pass computes F = -dE/dR
                    R_req = R_b.detach().requires_grad_(True)
                    with amp_ctx():
                        e_pred, _ = core_fn(R_req, z_b)
                    grad_r = torch.autograd.grad(e_pred.sum(), R_req, create_graph=False, retain_graph=False)[0]
                    return e_pred.detach().float(), (-grad_r).detach().float()

                try:
                    stats, (e_out, f_out) = _measure_callable(
                        _run_step, device, warmup_iters=warmup_iters, bench_iters=bench_iters
                    )
                    med_s = max(stats["latency_median_ms"] / 1000.0, 1e-9)
                    stats["throughput_structs_per_s"] = round(B / med_s, 1)
                    stats["throughput_atoms_per_s"] = round((B * n_atoms) / med_s, 1)

                    if mode == "fp32_eager":
                        ref_e, ref_f = e_out.detach().cpu(), f_out.detach().cpu()
                        stats["energy_drift_mae_mev"] = 0.0
                        stats["force_drift_mae_mev_ang"] = 0.0
                        stats["force_drift_max_mev_ang"] = 0.0
                    elif ref_e is not None and ref_f is not None:
                        e_diff = torch.abs(e_out.detach().cpu() - ref_e) * 1000.0
                        f_diff = torch.abs(f_out.detach().cpu() - ref_f) * 1000.0
                        stats["energy_drift_mae_mev"] = round(float(e_diff.mean().item()), 5)
                        stats["force_drift_mae_mev_ang"] = round(float(f_diff.mean().item()), 5)
                        stats["force_drift_max_mev_ang"] = round(float(f_diff.max().item()), 4)

                    b_results[mode] = stats
                except Exception as exc:
                    b_results[mode] = {"status": "runtime_error", "error": f"{type(exc).__name__}: {exc}"[:300]}

            # Compute speedup vs fp32_eager
            base_lat = b_results.get("fp32_eager", {}).get("latency_median_ms")
            if base_lat:
                for mode, m_res in b_results.items():
                    if m_res.get("status") == "ok":
                        m_res["speedup_vs_fp32_eager"] = round(base_lat / max(m_res["latency_median_ms"], 1e-6), 3)

            model_rows[str(B)] = b_results

        out["models"][tag] = model_rows

    return out


def benchmark_pinn_inference(
    pinn_model: SemiconductorThermalPINN,
    device: torch.device,
    *,
    batch_sizes: list[int] | None = None,
    warmup_iters: int = 12,
    bench_iters: int = 40,
) -> dict[str, Any]:
    """Benchmark FP32 vs BF16 vs torch.compile for PINN forward evaluation & 2nd-order Laplacian PDE residual."""
    bsizes = batch_sizes or [256, 4096, 16384, 65536]
    use_cuda = device.type == "cuda"
    bf16_ok = use_cuda and torch.cuda.is_bf16_supported()

    modes = ["fp32_eager"]
    if bf16_ok:
        modes.append("bf16_amp_eager")
    if use_cuda and hasattr(torch, "compile"):
        modes.append("fp32_compile")
        if bf16_ok:
            modes.append("bf16_amp_compile")

    base_model = copy.deepcopy(pinn_model).to(device).eval()
    compiled_fwd: Any = None
    if any("compile" in m for m in modes):
        try:
            compiled_fwd = torch.compile(base_model, mode="default")
        except Exception:
            compiled_fwd = None

    out: dict[str, Any] = {"batch_sizes": bsizes, "modes": modes, "workloads": {}}

    for workload in ("field_forward", "laplacian_pde_residual"):
        w_rows: dict[str, dict[str, Any]] = {}
        for B in bsizes:
            rng = torch.Generator(device="cpu").manual_seed(200 + B)
            xy = torch.rand((B, 2), generator=rng)
            params = torch.tensor([0.5, 0.5, 1.0]).unsqueeze(0).expand(B, 3)
            inp_b = torch.cat([xy, params], dim=-1).to(device=device, dtype=torch.float32)

            ref_val: torch.Tensor | None = None
            b_results: dict[str, Any] = {}

            for mode in modes:
                is_bf16 = "bf16" in mode
                is_compile = "compile" in mode
                if is_compile and compiled_fwd is None:
                    b_results[mode] = {"status": "compile_error", "error": "torch.compile unavailable"}
                    continue

                amp_ctx = (
                    (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16))
                    if is_bf16
                    else nullcontext
                )
                mdl = compiled_fwd if (is_compile and workload == "field_forward") else base_model

                def _run_pinn() -> torch.Tensor:
                    if workload == "field_forward":
                        with torch.no_grad(), amp_ctx():
                            return mdl(inp_b).float()
                    # 2nd-order Laplacian autograd
                    x_req = inp_b.detach().requires_grad_(True)
                    with amp_ctx():
                        u = (compiled_fwd if is_compile else base_model)(x_req)
                        g = torch.autograd.grad(u.sum(), x_req, create_graph=True, retain_graph=True)[0]
                        d2x = torch.autograd.grad(g[:, 0:1].sum(), x_req, create_graph=False, retain_graph=True)[0][:, 0:1]
                        d2y = torch.autograd.grad(g[:, 1:2].sum(), x_req, create_graph=False, retain_graph=False)[0][:, 1:2]
                        lap = -(d2x + d2y)
                    return lap.detach().float()

                try:
                    stats, val_out = _measure_callable(
                        _run_pinn, device, warmup_iters=warmup_iters, bench_iters=bench_iters
                    )
                    med_s = max(stats["latency_median_ms"] / 1000.0, 1e-9)
                    stats["throughput_points_per_s"] = round(B / med_s, 1)
                    if mode == "fp32_eager":
                        ref_val = val_out.detach().cpu()
                        stats["numeric_drift_mae"] = 0.0
                        stats["numeric_drift_rel_pct"] = 0.0
                    elif ref_val is not None:
                        diff = torch.abs(val_out.detach().cpu() - ref_val)
                        stats["numeric_drift_mae"] = round(float(diff.mean().item()), 5)
                        denom = max(float(torch.abs(ref_val).mean().item()), 1e-9)
                        stats["numeric_drift_rel_pct"] = round(float(diff.mean().item() / denom * 100.0), 4)
                    b_results[mode] = stats
                except Exception as exc:
                    b_results[mode] = {"status": "runtime_error", "error": f"{type(exc).__name__}: {exc}"[:300]}

            base_lat = b_results.get("fp32_eager", {}).get("latency_median_ms")
            if base_lat:
                for m_res in b_results.values():
                    if m_res.get("status") == "ok":
                        m_res["speedup_vs_fp32_eager"] = round(base_lat / max(m_res["latency_median_ms"], 1e-6), 3)

            w_rows[str(B)] = b_results
        out["workloads"][workload] = w_rows

    return out
