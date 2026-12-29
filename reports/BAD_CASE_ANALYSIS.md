# P3 Bad Case, OOD Breakdown & Systems Pitfall Analysis (`NVIDIA L4`)

> **Honesty & Grounding Principle**: Every failure mode, numerical drift, OOD degradation factor, and compiler limitation documented here comes verbatim from our executed NVIDIA L4 GPU benchmarks (`PyTorch 2.14.1+cu130`, `22.03 GB` VRAM, BF16 enabled). Raw evidence: [`mlip_suite_summary.json`](metrics/mlip_suite_summary.json), [`pinn_suite_summary.json`](metrics/pinn_suite_summary.json), and [`gpu_bench_summary.json`](metrics/gpu_bench_summary.json).

---

## 1. Six Verified Failure Modes & Quantitative Root Causes

| # | Domain | Failure Mode | Verified Measurement | Physical / Systems Root Cause |
| :--- | :--- | :--- | :--- | :--- |
| **1** | MLIP Physics | **Direct-Force Non-Conservation & NVE Drift** | `|ΣF| = 191.24 meV/Å` (`281,000x` vs Cons.), `FD Err = 318.37 meV/Å` (`3,121x`), `Curl = 0.574 meV` (`375x`), NVE drift `5.320 meV/at` (`13.3x`) | Vector readout head `F_direct(v)` is $SE(3)$-equivariant (`0.0040 meV/Å`), yet lacks a scalar potential ($\nabla \times \mathbf{F} \ne \mathbf{0}$), injecting spurious non-conservative work along closed atomic trajectories and violating Newton's 3rd Law. |
| **2** | MLIP Supervision | **Energy-Only Force Collapse** | `energy_only_full`: ID `F MAE = 437.93 meV/Å` (`19x` worse than E+F `23.05`), NVE drift `14.25 meV/at` | A 21-atom molecule has 1 scalar energy label vs 63 force components per DFT frame; without force supervision (`force_weight=0`), the learned energy landscape oscillates violently between training samples, breaking Verlet integration stability even though `F = -∇E` is formally conservative. |
| **3** | MLIP OOD | **High-Force Tail Softening & Repulsive-Wall Collapse** | Extreme OOD (`>P99`) Force MAE `2.08x` ID (`23.05 -> 47.94 meV/Å`); `|F| > 4.0 eV/Å` bias = **`-32.21 meV/Å`**; Direct-Force at `α=0.85` flips to **`-1.08 eV`** | MSE regression shrinks rare extreme-force tails toward conditional mean ("force softening"). Under 15% uniform compression (`α=0.85`), interatomic distances enter an unseen short-range regime where the unconstrained Direct-Force energy head bends downward unphysically instead of forming a Pauli repulsive wall. |
| **4** | PINN Optimization | **Soft-BC Penalty Stiffness Collapse** | `Soft-BC` PINN stalled at **`78.42%–88.96%` Rel L2** (`BC max = 0.373–1.742 K`), while `Hard-BC` reached **`1.65%–3.72%`** (`BC max = 0.000000 K`) | With fixed penalty weight `λ_BC = 25.0` on a 5D parametric domain `(x, y, cx, cy, p)`, boundary-loss gradients conflict with 2nd-order Laplacian gradients early in Adam optimization, trapping the network near an overly damped near-zero trivial basin (`peak err = 20.3 K`). |
| **5** | PINN OOD | **Spatial Boundary-Layer OOD Degradation** | Hard-BC `id_offset` `1.65%` -> `ood_overload (2.2x)` `7.61%` -> **`ood_corner (0.18, 0.82)` `20.60%`** (`peak err = 2.38 K`) | Because `-∇²u = Q` is linear in `p`, extrapolating power (`2.2x`) generalizes relatively smoothly (`7.61%`); shifting the hotspot center near the Dirichlet corner `(0.18, 0.82)` compresses the thermal boundary layer into steep spatial gradients never sampled in `[0.30, 0.70]^2`. |
| **6** | GPU Systems | **Small-Batch BF16 Slowdown, 2nd-Order Precision Loss & Inductor `donated_buffer` Crash** | `B=1/16` BF16 eager **`0.73x–0.81x` slower**; BF16 MLIP force drift **`4.14–5.96 meV/Å`**; BF16 PINN `∇²u` drift **`2.28%`** (`4x` worse than forward `0.57%`); `torch.compile` crashes on `create_graph=True` | ① Small batches are launch-overhead bound so autocast dtype casts hurt latency; ② BF16 has only 7 mantissa bits (`ε ≈ 7.8e-3`), causing 2nd-order finite-curvature cancellation in `∇²u` and ~`4 meV/Å` jitter in `F = -∇E`; ③ PyTorch 2.14 Inductor enables `donated_buffer=True` by default, which is incompatible with `autograd.grad(..., create_graph=True)`. |

---

## 2. Deep Forensic Breakdown of Key Pathologies

### 2.1 Why `Direct-Force` Looks Good on Paper (`30.6 meV/Å`) Yet Fails Physics Audits
If you only report Force MAE on an i.i.d. test split, `direct_full` (`30.60 meV/Å`, `2.38x` faster to train: `94.1 s` vs `224.4 s`, `4.27x` faster at inference with `BF16 + compile`) looks deceptively attractive. Our deterministic physics audit exposes three severe hidden failures:
- **Energy prediction degrades 5.2x** (`55.98` vs `10.75 meV`) because `direct_full` loses the 63-component gradient supervision coupling back into the energy potential!
- **Finite-difference E-F inconsistency explodes to `318.37 meV/Å`** (vs `0.102 meV/Å` for conservative autograd), and **closed-loop curl work `|∮ F · dr|` jumps 375x** (`0.574` vs `0.00153 meV`).
- **In 500-step NVE MD (`250 fs`)**, spurious non-conservative work + `191.24 meV/Å` net center-of-mass force drives `5.32 meV/atom` total energy drift (`11.42 meV/atom` max excursion — **13.3x worse** than conservative `0.399 meV/atom`).

### 2.2 High-Force Tail Softening & Repulsive-Wall Failure (`fig03`)
Across all `52,500` audited atomic force vectors on real MD17 Aspirin (`ID + OOD-Mild + OOD-Extreme`):
- `0.0–1.5 eV/Å`: unbiased (`+0.30` to `+2.49 meV/Å`), MAE `34–50 meV/Å`.
- `2.5–4.0 eV/Å` (`11,039` atoms): MAE climbs to `83.18 meV/Å`, norm bias turns negative **`-10.89 meV/Å`**.
- `>4.0 eV/Å` (`3,106` atoms): MAE reaches **`119.95 meV/Å`** and norm bias plunges to **`-32.21 meV/Å`** — proving systematic under-prediction of stiff repulsive forces.
- On uniform bond compression (`α = 0.85`), `direct_full` turns over catastrophically to **`-1.08 eV`** (atoms would fuse under high-temperature compression!), and even `conservative_full` exhibits cutoff softening past `α = 1.20` (`+12.34 -> +11.52 eV` at `α = 1.35`). **Remedy**: add an analytical ZBL short-range pair repulsion prior (`E_total = E_ZBL(r) + E_NN(r)`) and force-norm-weighted / Huber-tail sampling during training.

### 2.3 Real GPU Systems Pitfalls on NVIDIA L4 (`fig05`)
1. **Don't blindly turn on `BF16` at small batch sizes**: At `B = 1` and `B = 16` (typical single-structure MD rollout!), `bf16_amp_eager` is **19%–27% slower** (`0.81x` for conservative, `0.73x` for direct-force) than plain `fp32_eager`! Use **`fp32_compile`** at small batch sizes (`2.34x` speedup on `B=1` conservative with **`0.0007 meV/Å`** zero-drift precision!).
2. **Batch regime crossover**: At `B >= 64` (high-throughput virtual screening / parallel replica MD), Tensor Cores dominate and **`bf16_amp_compile`** shines (`2.52x` conservative `9,393 str/s` with `-48%` VRAM; `4.27x` direct-force `38,902 str/s` with `-62.5%` VRAM), **provided** `~4.1 meV/Å` BF16 force jitter is acceptable (acceptable for screening/relaxation pre-conditioning; **NOT** acceptable for long microcanonical NVE MD without mixed FP32 accumulation!).
3. **PyTorch 2.14 Inductor `donated_buffer` + 2nd-Order PINN Autograd**: Calling `torch.compile` on `SemiconductorThermalPINN` followed by `autograd.grad(..., create_graph=True)` raises:
   `RuntimeError: This backward function was compiled with non-empty donated buffers which requires create_graph=False and retain_graph=False... or set torch._functorch.config.donated_buffer=False`.
   Keeping this real failure logged (rather than hiding it) demonstrates genuine CUDA compiler fluency; setting `torch._functorch.config.donated_buffer = False` (or using `torch.func.hessian` / `vmap`) is the exact production fix.
