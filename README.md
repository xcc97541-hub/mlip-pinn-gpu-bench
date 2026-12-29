# mlip-pinn-gpu-bench

**PyTorch Equivariant MLIP & Semiconductor Thermal PINN: Physical Conservation, OOD Extrapolation Diagnosis, and CUDA FP32 / BF16 / `torch.compile` Inference Benchmark**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#reproducibility)
[![Pure PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.14%2Bcu130%20Pure%20Autograd-ee4c2c.svg)](#architecture)
[![NVIDIA L4 Verified](https://img.shields.io/badge/GPU%20Verified-NVIDIA%20L4%2022GB%20%7C%20BF16-76b900.svg)](#verified-nvidia-l4-results)

`mlip-pinn-gpu-bench` is a dual-track scientific PyTorch benchmark bridging **AI4Materials (Machine Learning Interatomic Potentials on real MD17 DFT trajectories)** and **Semiconductor Physics Simulation (2D Silicon-Die Parametric Thermal PINN)**, with rigorous verification across three pillars that toy implementations ignore:
1. **Exact Physical Consistency**: $SE(3)$ equivariance, Newton's 3rd Law ($\sum_i \mathbf{F}_i = \mathbf{0}$), Energy-Force finite-difference consistency, closed-loop curl work ($\oint \mathbf{F}\cdot d\mathbf{r}$), 500-step NVE Velocity-Verlet MD energy drift, and exact Hard-BC vs Soft-BC Dirichlet PDE satisfaction.
2. **Real OOD Extrapolation Diagnosis**: Energy-stratified unseen DFT tails (`ID <= P80` vs `OOD-Mild P80–P95` vs `OOD-Extreme > P99`), force-magnitude calibration bias, radial bond compression/stretch stress curves, and spatial-corner vs power-overload PINN extrapolation.
3. **Production CUDA Systems Profiling (NVIDIA L4)**: Synchronized `torch.cuda.Event` latency, throughput, peak VRAM, and **numerical precision drift** across `FP32 Eager`, `BF16 AMP`, `FP32 torch.compile`, and `BF16 torch.compile` for both 1st-order autograd MLIPs and 2nd-order Laplacian PINNs.

---

## Architecture

Zero third-party graph/equivariance wheel dependencies (`e3nn`/PyG not required): both tracks are implemented cleanly in native PyTorch 2.x with dense static-shape tensor contractions for full `torch.compile` compatibility.

```mermaid
flowchart TB
    subgraph TrackA["Track A: Real MD17 DFT Equivariant MLIP (Uracil 133k -> Aspirin 211k)"]
        D["MD17 Real DFT (.npz)\nEnergy-Stratified Splits:\nID <= P80 | Mild P80-95 | Ext > P99"] --> M["PaiNN-Style SE(3)-Equivariant MLIP\nC^2 Poly Cutoff + Bessel RBF\nScalar (s) + 3D Vector (v) Message Passing"]
        M --> C["Conservative Head\nF = -autograd(E, R)"]
        M --> DF["Direct-Force Head\nF = EquivLinear(v)"]
        M --> FT["Transfer Fine-Tuning\nUracil (3k) -> Aspirin (200)"]
        C & DF --> PA["Physics Audit & NVE MD\nSE(3) | Newton 3rd | FD E-F\nCurl oint F.dr | 500-step Verlet"]
        C & DF & FT --> OOD["OOD Extrapolation\nP80-95 / >P99 / Force Bins\nRadial Compression α=0.85..1.35"]
    end

    subgraph TrackB["Track B: 2D Silicon Die Thermal PINN (-∇²u = Q)"]
        P["Parametric Inputs (x,y,cx,cy,p)\nID: cx,cy in [0.3,0.7], p in [0.6,1.4]"] --> SB["Soft-BC Penalty PINN"]
        P --> HB["Hard-BC Ansatz PINN\nu = 16x(1-x)y(1-y)·MLP"]
        SB & HB --> FD["Exact 81x81 Sparse FD Reference\nID + OOD Corner + OOD 2.2x Power"]
    end

    C & DF & HB --> GPU["NVIDIA L4 CUDA Systems Bench\nFP32 / BF16 / torch.compile\nLatency | Throughput | Peak VRAM | Drift"]
```

---

## Verified NVIDIA L4 Results

All numbers below are measured live on **NVIDIA L4 (`22.03 GB` VRAM, `PyTorch 2.14.1+cu130`, `BF16=True`)** from real public PBE+vdW DFT trajectories (`md17_uracil.npz`: `133,770` frames, `12` atoms; `md17_aspirin.npz`: `211,762` frames, `21` atoms). Full auto-generated tables: [`reports/P3_BENCHMARK_REPORT.md`](reports/P3_BENCHMARK_REPORT.md).

### 1. MD17 Aspirin DFT Ablation & Cross-Molecule Transfer Fine-Tuning

*(Uracil pretraining on `3,000` DFT frames reached validation **`E MAE = 4.37 meV`**, **`F MAE = 8.42 meV/Å`** in `212.1 s`.)*

| Model Variant | Train Frames | Force Mode | ID E MAE (meV) | ID F MAE (meV/Å) | OOD-Mild F (`P80–95`) | OOD-Extreme F (`>P99`) | Ext/ID Ratio | Train Time |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`conservative_full`** | 2,000 | `conservative` | **10.75** (`0.51/at`) | **23.05** | **31.70** | **47.94** | `2.08x` | 224.4 s |
| `direct_full` | 2,000 | `direct` | 55.98 (`5.2x` worse) | 30.60 | 40.77 | 57.53 | `1.88x` | 94.1 s |
| `energy_only_full` | 2,000 | `conservative` | 86.68 | 437.93 (`19x` worse) | 536.58 | 663.84 | `1.52x` | 93.8 s |
| `scratch_low200` | 200 | `conservative` | 31.96 | 82.52 | 105.98 | 141.97 | `1.72x` | 61.9 s |
| **`finetuned_low200` (Uracil -> Asp)** | 200 | `conservative` | **27.38** (`-14.3%`) | **72.89** (`-11.7%`) | **91.55** (`-13.6%`) | **122.99** (`-13.4%`) | `1.69x` | 62.1 s |

![MLIP Ablations & Transfer Fine-Tuning](reports/figures/fig01_mlip_ablations_and_finetune.png)

### 2. Deterministic Physical Conservation & 500-Step NVE Velocity-Verlet MD (`250 fs, 300 K`)

| Model Variant | SE(3) F Equiv (meV/Å) | Newton 3rd Law `\|ΣF\|` | E-F Finite-Diff Err | Closed-Loop Curl `\|∮F·dr\|` (meV) | NVE Final Drift (meV/at) | NVE Max Drift (meV/at) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`conservative_full`** | `0.00401` | **`0.00068`** | **`0.102`** | **`0.00153`** | **`0.399`** | **`0.791`** |
| `direct_full` | `0.00404` | `191.238` (`281,000x`) | `318.367` (`3,121x`) | `0.57395` (`375x`) | `5.320` (`13.3x`) | `11.423` (`14.4x`) |
| `energy_only_full` | `0.00381` | `0.00063` | `0.091` | `0.00281` | `14.249` (`35.7x`) | `14.610` |

![Physics Conservation & NVE Drift](reports/figures/fig02_physics_conservation_and_nve.png)

### 3. OOD Extrapolation & High-Force Tail Calibration Diagnosis

- **High-Force Softening**: On `conservative_full`, atoms with `|F_DFT| > 4.0 eV/Å` suffer `119.95 meV/Å` vector error and **`-32.21 meV/Å` systematic under-prediction bias** (vs unbiased `+0.30 meV/Å` at `0.5–1.0 eV/Å`).
- **Repulsive-Wall Breakdown**: At 15% uniform bond compression (`α = 0.85`), `direct_full` collapses unphysically to **`ΔE = -1.08 eV`**, whereas `conservative_full` preserves a steep `+13.14 eV` repulsive barrier.

![OOD Extrapolation Diagnosis](reports/figures/fig03_ood_extrapolation_diagnosis.png)

### 4. 2D Semiconductor Silicon-Die Thermal PINN (`Soft-BC` vs `Hard-BC` & OOD)

| Scenario | Regime | Soft-BC Rel L2 | Hard-BC Rel L2 | Soft-BC Max BC Err | Hard-BC Max BC Err | Hard-BC Peak ΔT Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `id_center` (`0.50, 0.50, 1.0x`) | `ID` | 78.42% | **3.72%** (`21.1x` better) | 0.3729 K | **`0.000000 K`** | 0.992 K |
| `id_offset` (`0.35, 0.65, 1.2x`) | `ID` | 80.17% | **1.65%** (`48.7x` better) | 0.5079 K | **`0.000000 K`** | 0.343 K |
| `ood_corner` (`0.18, 0.82, 1.0x`) | `OOD_spatial` | 72.22% | **20.60%** | 0.4076 K | **`0.000000 K`** | 2.376 K |
| `ood_overload` (`0.50, 0.50, 2.2x`) | `OOD_power` | 88.96% | **7.61%** | 1.7423 K | **`0.000000 K`** | 2.303 K |

![2D Semiconductor Thermal PINN](reports/figures/fig04_pinn_thermal_bc_and_ood.png)

### 5. NVIDIA L4 GPU Acceleration, Peak VRAM & Precision Drift Highlights

| Workload | Batch | FP32 Eager | BF16 Eager | FP32 `torch.compile` | BF16 `torch.compile` | Peak VRAM Savings | Precision Drift vs FP32 |
| :--- | ---: | :--- | :--- | :--- | :--- | ---: | :--- |
| `MLIP Conservative (∇E)` | 1 | `94.2 str/s` (`10.62 ms`) | `76.8 str/s` (`0.81x`) | **`220.3 str/s` (`2.34x`)** | `191.2 str/s` (`2.03x`) | `-8.1%` (`22.6 MB`) | Compile FP32: `0.0007 meV/Å` |
| `MLIP Conservative (∇E)` | 64 | `3,722 str/s` (`17.20 ms`) | `4,408 str/s` (`1.18x`) | `4,104 str/s` (`1.10x`) | **`9,393 str/s` (`2.52x`)** | **`-48.1%`** (`431->224 MB`) | BF16: `4.14 meV/Å` |
| `MLIP Direct-Force` | 256 | `9,118 str/s` (`28.08 ms`) | `14,331 str/s` (`1.57x`) | `11,610 str/s` (`1.27x`) | **`38,902 str/s` (`4.27x`)** | **`-62.5%`** (`459->172 MB`) | BF16: `5.88 meV/Å` |
| `PINN Field Forward (u)` | 65,536 | `33.69 Mpts/s` | `91.49 Mpts/s` (`2.71x`) | `36.18 Mpts/s` (`1.07x`) | **`101.75 Mpts/s` (`3.02x`)** | **`-38.8%`** (`82->50 MB`) | BF16: `0.57%` |
| `PINN 2nd-Order ∇²u` | 65,536 | `2.39 Mpts/s` | **`5.84 Mpts/s` (`2.44x`)** | *Inductor `donated_buffer` err* | *Inductor `donated_buffer` err* | **`-43.9%`** (`727->408 MB`) | BF16: **`2.28%`** (`4x` vs fwd!) |

![GPU Inference Acceleration & Drift](reports/figures/fig05_gpu_precision_compile_bench.png)

> See [`reports/BAD_CASE_ANALYSIS.md`](reports/BAD_CASE_ANALYSIS.md) for full root-cause analysis of Direct-Force NVE drift, high-force tail softening, Soft-BC optimization stiffness, spatial OOD corner error, small-batch BF16 slowdown, and the PyTorch 2.14 Inductor double-backward `donated_buffer` pitfall.

---

## Repository Layout

```text
mlip-pinn-gpu-bench/
├── configs/p3_l4_bench.yaml              # All seeds, split sizes, training & GPU benchmark settings
├── notebooks/colab_p3_runner.ipynb       # One-click Google Colab Pro (NVIDIA L4/A100) reproduction notebook
├── scripts/
│   ├── 01_download_md17.py               # Downloads & audits real MD17 Uracil & Aspirin DFT .npz files
│   ├── 02_run_mlip_suite.py              # Runs all 6 MLIP models, transfer FT, conservation, NVE MD & OOD
│   ├── 03_run_pinn_suite.py              # Trains Soft-BC vs Hard-BC 2D silicon thermal PINN + FD OOD eval
│   ├── 04_run_gpu_benchmark.py           # Synchronized CUDA FP32/BF16/torch.compile throughput, VRAM & drift
│   ├── 05_generate_reports.py            # Renders fig01–fig05 + P3_BENCHMARK_REPORT.md
│   └── run_p3_all.sh                     # End-to-end reproducible shell pipeline
├── src/phys_bench/
│   ├── data/md17.py                      # MD17 downloader & leakage-free energy-stratified ID/OOD splits
│   ├── models/                           # mlip.py (SE(3)-equivariant PaiNN-style MLIP), thermal_pinn.py + FD solver
│   ├── physics/                          # conservation.py (SE(3)/Newton/FD/Curl/Verlet MD), ood.py
│   ├── train/                            # train_mlip.py, train_pinn.py
│   ├── bench/gpu_bench.py                # CUDA event timing, peak VRAM, numerical drift auditor
│   └── report/figures.py                 # Publication plots & markdown report builder
├── tests/                                # 7 deterministic unit tests covering symmetry, conservation, FD & bench
└── reports/
    ├── P3_BENCHMARK_REPORT.md            # Complete auto-generated tables
    ├── BAD_CASE_ANALYSIS.md              # 6 forensic failure & systems pitfall analyses
    ├── INTERVIEW_AND_RESUME_KIT.md       # STAR bullets (CN/EN) + 1-page chart index + 10 deep Q&As
    ├── figures/                          # fig01–fig05 verified PNGs
    └── metrics/                          # Complete raw JSON logs
```

---

## Reproducibility

```bash
# 1. Install package & test dependencies
pip install -e ".[dev]"

# 2. Run all 7 deterministic unit tests (verifies SE(3), Newton 3rd Law, curl-free forces, Verlet MD, FD & PINN)
pytest -v

# 3. Execute the entire real-DFT + PINN + CUDA benchmark pipeline end-to-end (~16 min on NVIDIA L4)
bash scripts/run_p3_all.sh configs/p3_l4_bench.yaml
```

Or open [`notebooks/colab_p3_runner.ipynb`](notebooks/colab_p3_runner.ipynb) in Google Colab Pro (NVIDIA L4 / A100) to run and export all verified metrics and figures directly.
