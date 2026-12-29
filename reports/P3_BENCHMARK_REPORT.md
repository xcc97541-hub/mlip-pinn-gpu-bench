# P3 Verified MLIP & PINN GPU Benchmark Report (`NVIDIA L4`)

- **Hardware**: `NVIDIA L4` (`22.03 GB` VRAM), PyTorch `2.14.1+cu130`, BF16 supported: `True`

## 1. Real MD17 Aspirin DFT Ablation & Transfer Fine-Tuning

| Model Variant | Train Frames | Force Mode | ID E MAE (meV) | ID F MAE (meV/Å) | OOD-Mild F MAE | OOD-Extreme F MAE | Ext/ID Ratio | Train Time (s) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `conservative_full` | 2,000 | `conservative` | 10.75 | **23.05** | 31.70 | 47.94 | `2.08x` | 224.4 |
| `direct_full` | 2,000 | `direct` | 55.98 | **30.60** | 40.77 | 57.53 | `1.88x` | 94.1 |
| `energy_only_full` | 2,000 | `conservative` | 86.68 | **437.93** | 536.58 | 663.84 | `1.52x` | 93.8 |
| `scratch_low200` | 200 | `conservative` | 31.96 | **82.52** | 105.98 | 141.97 | `1.72x` | 61.9 |
| `finetuned_low200` | 200 | `conservative` | 27.38 | **72.89** | 91.55 | 122.99 | `1.69x` | 62.1 |

## 2. Deterministic Physical Conservation & 500-Step NVE Velocity-Verlet MD

| Model Variant | SE(3) F Equiv (meV/Å) | Newton 3rd Law `|ΣF|` | E-F Finite-Diff Err | Closed-Loop Curl `|∮F·dr|` (meV) | NVE Final Drift (meV/at) | NVE Max Drift | Exploded? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `conservative_full` | 0.00401 | 0.00068 | 0.102 | 0.00153 | 0.399 | 0.791 | `False` |
| `direct_full` | 0.00404 | 191.23819 | 318.367 | 0.57395 | 5.320 | 11.423 | `False` |
| `energy_only_full` | 0.00381 | 0.00063 | 0.091 | 0.00281 | 14.249 | 14.610 | `False` |

## 3. 2D Semiconductor Thermal PINN (Soft-BC vs Hard-BC & OOD Extrapolation)

| Scenario | Regime | Soft-BC Rel L2 (%) | Hard-BC Rel L2 (%) | Soft-BC Boundary Max (K) | Hard-BC Boundary Max (K) | Soft Peak Err (K) | Hard Peak Err (K) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `id_center` | `ID` | 78.417% | **3.716%** | 0.3729 | **0.000000** | 20.290 | 0.992 |
| `id_offset` | `ID` | 80.174% | **1.646%** | 0.5079 | **0.000000** | 22.350 | 0.343 |
| `ood_corner` | `OOD_spatial` | 72.216% | **20.603%** | 0.4076 | **0.000000** | 9.761 | 2.376 |
| `ood_overload` | `OOD_power` | 88.961% | **7.613%** | 1.7423 | **0.000000** | 48.997 | 2.303 |

## 4. GPU Inference Acceleration & Precision Drift Benchmark

| Workload | Batch | Mode | Median Lat (ms) | Throughput | Speedup vs FP32 | Peak VRAM (MB) | Numerical Drift vs FP32 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `mlip/conservative_autograd` | 1 | `fp32_eager` | 10.615 | 94.2 str/s | `1.00x` | 24.6 | F=0.0000 meV/Å |
| `mlip/conservative_autograd` | 1 | `bf16_amp_eager` | 13.020 | 76.8 str/s | `0.81x` | 24.2 | F=4.1971 meV/Å |
| `mlip/conservative_autograd` | 1 | `fp32_compile` | 4.538 | 220.3 str/s | `2.34x` | 23.1 | F=0.0007 meV/Å |
| `mlip/conservative_autograd` | 1 | `bf16_amp_compile` | 5.231 | 191.2 str/s | `2.03x` | 22.6 | F=4.1921 meV/Å |
| `mlip/conservative_autograd` | 16 | `fp32_eager` | 10.610 | 1,508.1 str/s | `1.00x` | 120.5 | F=0.0000 meV/Å |
| `mlip/conservative_autograd` | 16 | `bf16_amp_eager` | 13.341 | 1,199.3 str/s | `0.80x` | 97.8 | F=4.1762 meV/Å |
| `mlip/conservative_autograd` | 16 | `fp32_compile` | 4.605 | 3,474.6 str/s | `2.30x` | 93.4 | F=0.0006 meV/Å |
| `mlip/conservative_autograd` | 16 | `bf16_amp_compile` | 5.472 | 2,924.1 str/s | `1.94x` | 70.7 | F=4.0855 meV/Å |
| `mlip/conservative_autograd` | 64 | `fp32_eager` | 17.195 | 3,721.9 str/s | `1.00x` | 430.8 | F=0.0000 meV/Å |
| `mlip/conservative_autograd` | 64 | `bf16_amp_eager` | 14.519 | 4,408.1 str/s | `1.18x` | 337.1 | F=4.2334 meV/Å |
| `mlip/conservative_autograd` | 64 | `fp32_compile` | 15.595 | 4,103.9 str/s | `1.10x` | 320.9 | F=0.0006 meV/Å |
| `mlip/conservative_autograd` | 64 | `bf16_amp_compile` | 6.814 | 9,392.8 str/s | `2.52x` | 223.6 | F=4.1428 meV/Å |
| `mlip/conservative_autograd` | 256 | `fp32_eager` | 70.385 | 3,637.2 str/s | `1.00x` | 1653.7 | F=0.0000 meV/Å |
| `mlip/conservative_autograd` | 256 | `bf16_amp_eager` | 50.135 | 5,106.3 str/s | `1.40x` | 1276.6 | F=4.2257 meV/Å |
| `mlip/conservative_autograd` | 256 | `fp32_compile` | 62.631 | 4,087.4 str/s | `1.12x` | 1211.5 | F=0.0006 meV/Å |
| `mlip/conservative_autograd` | 256 | `bf16_amp_compile` | 27.905 | 9,173.8 str/s | `2.52x` | 826.7 | F=4.1396 meV/Å |
| `mlip/direct_force_head` | 1 | `fp32_eager` | 3.910 | 255.7 str/s | `1.00x` | 20.2 | F=0.0000 meV/Å |
| `mlip/direct_force_head` | 1 | `bf16_amp_eager` | 5.385 | 185.7 str/s | `0.73x` | 21.2 | F=4.7743 meV/Å |
| `mlip/direct_force_head` | 1 | `fp32_compile` | 1.392 | 718.6 str/s | `2.81x` | 19.5 | F=0.0008 meV/Å |
| `mlip/direct_force_head` | 1 | `bf16_amp_compile` | 1.983 | 504.3 str/s | `1.97x` | 19.1 | F=5.0997 meV/Å |
| `mlip/direct_force_head` | 16 | `fp32_eager` | 3.987 | 4,012.5 str/s | `1.00x` | 46.1 | F=0.0000 meV/Å |
| `mlip/direct_force_head` | 16 | `bf16_amp_eager` | 5.468 | 2,926.3 str/s | `0.73x` | 46.5 | F=5.8426 meV/Å |
| `mlip/direct_force_head` | 16 | `fp32_compile` | 1.388 | 11,527.4 str/s | `2.87x` | 36.2 | F=0.0006 meV/Å |
| `mlip/direct_force_head` | 16 | `bf16_amp_compile` | 2.008 | 7,969.7 str/s | `1.99x` | 28.1 | F=5.8049 meV/Å |
| `mlip/direct_force_head` | 64 | `fp32_eager` | 7.408 | 8,639.8 str/s | `1.00x` | 129.4 | F=0.0000 meV/Å |
| `mlip/direct_force_head` | 64 | `bf16_amp_eager` | 5.530 | 11,573.0 str/s | `1.34x` | 128.2 | F=5.9645 meV/Å |
| `mlip/direct_force_head` | 64 | `fp32_compile` | 5.067 | 12,630.0 str/s | `1.46x` | 89.5 | F=0.0006 meV/Å |
| `mlip/direct_force_head` | 64 | `bf16_amp_compile` | 1.993 | 32,117.2 str/s | `3.72x` | 56.8 | F=5.9566 meV/Å |
| `mlip/direct_force_head` | 256 | `fp32_eager` | 28.077 | 9,117.8 str/s | `1.00x` | 458.8 | F=0.0000 meV/Å |
| `mlip/direct_force_head` | 256 | `bf16_amp_eager` | 17.864 | 14,330.7 str/s | `1.57x` | 450.3 | F=5.9335 meV/Å |
| `mlip/direct_force_head` | 256 | `fp32_compile` | 22.050 | 11,609.8 str/s | `1.27x` | 299.0 | F=0.0006 meV/Å |
| `mlip/direct_force_head` | 256 | `bf16_amp_compile` | 6.581 | 38,901.6 str/s | `4.27x` | 172.1 | F=5.8831 meV/Å |
| `pinn/field_forward` | 65,536 | `fp32_eager` | 1.945 | 33.69 Mpts/s | `1.00x` | 82.0 | rel=0.0000% |
| `pinn/field_forward` | 65,536 | `bf16_amp_eager` | 0.716 | 91.49 Mpts/s | `2.71x` | 50.3 | rel=0.5931% |
| `pinn/field_forward` | 65,536 | `fp32_compile` | 1.812 | 36.18 Mpts/s | `1.07x` | 82.2 | rel=0.0000% |
| `pinn/field_forward` | 65,536 | `bf16_amp_compile` | 0.644 | 101.75 Mpts/s | `3.02x` | 50.2 | rel=0.5729% |
| `pinn/laplacian_pde_residual` | 65,536 | `fp32_eager` | 27.369 | 2.39 Mpts/s | `1.00x` | 726.9 | rel=0.0000% |
| `pinn/laplacian_pde_residual` | 65,536 | `bf16_amp_eager` | 11.221 | 5.84 Mpts/s | `2.44x` | 407.6 | rel=2.2830% |
