# P3 简历 Bullet、核心可视化汇总与面试深挖题库 (`mlip-pinn-gpu-bench`)

> **真实性声明**：本文档所有量化指标均来自 NVIDIA L4 (`22.03 GB` VRAM, `PyTorch 2.14.1+cu130`, `BF16=True`) 实跑真实 MD17 DFT 轨迹（Uracil `133,770` 帧、Aspirin `211,762` 帧）与 2D 硅芯片参数化热传导 PINN 的原始日志，可在 [`reports/metrics/`](metrics/) 下逐条核验。

---

## 一、可直接写入简历的 STAR 量化 Bullet（中文 + 英文）

### 中文版本（3 条，兼顾半导体仿真与 AI4S/物理AI 双轨）

1. **纯 PyTorch 等变 MLIP 架构、跨分子微调与守恒律审计**：不依赖 `e3nn`/PyG，基于纯 PyTorch 实现 $C^2$ 光滑多项式截断 + 球贝塞尔径向基与标量-矢量 $SE(3)$ 等变消息传递势函数（`EquivariantMLIP`），在真实 MD17 DFT 轨迹上完成预训练与迁移微调消融：Uracil 预训练（`3,000` 帧）验证集达 **E=4.37 meV, F=8.42 meV/Å**，迁移微调至 200 帧低样本 Aspirin 较从零训练降低能量误差 **14.3%**（`31.96 -> 27.38 meV`）、受力误差 **11.7%**（`82.52 -> 72.89 meV/Å`）；2,000 帧守恒型全量模型达 **E=10.75 meV, F=23.05 meV/Å**，相比非守恒直接受力头在牛顿第三定律残差（`0.00068 vs 191.24 meV/Å`）、闭环旋度做功（`0.0015 vs 0.574 meV`，差 **375x**）及 500 步 NVE 分子动力学总能漂移（`0.399 vs 5.320 meV/atom`，优 **13.3x**）上展现决定性物理保真优势。
2. **真实 DFT 能量尾部分层 OOD 诊断与半导体热 PINN 硬边界消融**：按 DFT 势能分位数构造严格无泄漏的 ID（`≤P80`）/ OOD-Mild（`P80–P95`）/ OOD-Extreme（`>P99`）分层测试，量化发现极端高能构型受力误差退化 **2.08x**（`23.05 -> 47.94 meV/Å`）、`|F|>4.0 eV/Å` 强受力区存在 **`-32.21 meV/Å`** 系统性软化偏置，且直接受力头在 `15%` 键压缩下出现 `-1.08 eV` 非物理排斥壁坍塌；同期在 2D 硅芯片参数化热点热传导 PDE 上对比软惩罚与精确硬边界 PINN，Hard-BC 构造将 Dirichlet 边界误差压至 **`0.000000 K`**，ID 相对 L2 误差由 **78.42% 降至 3.72%**（`id_offset` 低至 **1.65%**），并量化角落热点空间 OOD（`20.60%`）与 `2.2x` 过载功耗 OOD（`7.61%`）的外推边界。
3. **NVIDIA L4 精度-吞吐-显存系统压测与编译器排障**：基于 `torch.cuda.Event` 与显存峰值探针完成 `FP32 Eager / BF16 AMP / FP32 torch.compile / BF16 torch.compile` 跨批大小（`B=1..256` 及 `65,536` 配点）系统压测；在大批次（`B=64/256`）下 `BF16 + torch.compile` 将守恒型 MLIP 吞吐提升 **2.52x**（`9,393 str/s`、峰值显存降 **48.1%**）、直接受力头提升 **4.27x**（`38,902 str/s`、显存降 **62.5%**）、PINN 场前向达 **101.75 Mpts/s（3.02x）**；同时实测暴露三项真实工程陷阱——小批次（`B=1/16`）`BF16 Eager` 因调度开销反慢 **19%–27%**（应选 `FP32 compile` 获 `2.34x` 且零精度漂移）、BF16 使 PINN 二阶拉普拉斯残差漂移放大 **4x**（`2.28% vs 0.57%`），以及 PyTorch 2.14 Inductor 默认 `donated_buffer` 在二阶自动微分（`create_graph=True`）下的编译冲突。

### English Version (3 Quantitative STAR Bullets)

1. **Pure-PyTorch SE(3)-Equivariant MLIP, Transfer Fine-Tuning & Conservation Audit**: Built a zero-dependency PaiNN-style equivariant neural potential ($C^2$ polynomial cutoff + Bessel RBF + scalar/vector message passing) in PyTorch on real MD17 DFT trajectories (Uracil `133k`, Aspirin `211k`); pretraining on Uracil (`3,000` frames, val `4.37 meV` / `8.42 meV/Å`) and fine-tuning on `200` Aspirin frames cut energy MAE by **14.3%** (`31.96 -> 27.38 meV`) and force MAE by **11.7%** (`82.52 -> 72.89 meV/Å`). On `2,000` Aspirin frames, conservative autograd forces (`10.75 meV`, `23.05 meV/Å`) outperformed a direct-force head by **5.2x** in energy MAE, **375x** in closed-loop curl work (`0.0015 vs 0.574 meV`), and **13.3x** in 500-step NVE Verlet energy drift (`0.399 vs 5.320 meV/atom`).
2. **Real-DFT OOD Degradation Diagnosis & Semiconductor Thermal PINN Hard-BC Ablation**: Stratified MD17 Aspirin by true DFT potential energy quantiles (`ID <= P80`, `P80–P95`, `>P99`), revealing `2.08x` extreme-tail force degradation, **`-32.21 meV/Å`** force-softening bias above `4.0 eV/Å`, and unphysical repulsive-wall collapse (`-1.08 eV` at `15%` compression) in the direct-force head; in parallel, built a parametric 2D silicon-die thermal PINN benchmarked against an `81×81` sparse FD reference, showing exact Hard-BC ansatz cuts ID L2 error from **78.42% to 3.72%** (`0.000000 K` boundary error) while isolating spatial-corner (`20.60%`) vs power-overload (`7.61%`) OOD regimes.
3. **NVIDIA L4 CUDA Profiling (`FP32` / `BF16` / `torch.compile`) & Precision-Speed Trade-Offs**: Profiled latency, throughput, peak VRAM, and numerical drift across batch sizes (`B=1..256` MLIP; `256..65,536` PINN); `BF16 + torch.compile` accelerated large-batch conservative MLIP by **2.52x** (`9,393 str/s`, `-48.1%` VRAM), direct-force MLIP by **4.27x** (`38,902 str/s`, `-62.5%` VRAM), and PINN forward pass by **3.02x** (`101.75 Mpts/s`), while uncovering small-batch `BF16` eager regression (`0.73x–0.81x`), `4x` larger BF16 drift in 2nd-order PINN Laplacians (`2.28%` vs `0.57%`), and PyTorch 2.14 Inductor `donated_buffer` incompatibility under `create_graph=True`.

---

## 二、一页可视化核心图表与答辩讲解索引

| 图表文件 | 核心看点（30 秒答辩话术） |
| :--- | :--- |
| [`fig01_mlip_ablations_and_finetune.png`](figures/fig01_mlip_ablations_and_finetune.png) | **五组真实 DFT 模型消融总览**：一眼对比守恒型（`23.0 meV/Å`）、直接受力头（能量误差恶化 `5.2x`）、纯能量训练（受力崩溃到 `437.9 meV/Å`）以及 Uracil→Aspirin 200 帧迁移微调的真实降误差收益。 |
| [`fig02_physics_conservation_and_nve.png`](figures/fig02_physics_conservation_and_nve.png) | **决定性物理守恒审计 + 500 步 NVE 分子动力学**：左图用对数坐标呈现两者同为精确 $SE(3)$ 等变（`4e-3 meV/Å`），但直接受力头在牛顿第三定律、有限差分一致性、闭环旋度做功上落后 3–5 个数量级；右图直击 NVE 轨迹中守恒型如直线般稳定（`0.40 meV/at`），直接受力头剧烈振荡漂移（`5.32 meV/at`）。 |
| [`fig03_ood_extrapolation_diagnosis.png`](figures/fig03_ood_extrapolation_diagnosis.png) | **三视角 OOD 退化诊断**：能量尾部分层（`2.08x` 退化）+ 强受力分桶校准偏置（`>4.0 eV/Å` 处 `-32.2 meV/Å` 软化）+ 径向键压缩曲线（直接受力头在 `α=0.85` 发生 `-1.08 eV` 排斥壁坍塌）。 |
| [`fig04_pinn_thermal_bc_and_ood.png`](figures/fig04_pinn_thermal_bc_and_ood.png) | **2D 硅芯片热传导 PINN 边界与 OOD 分析**：展示角落热点 OOD 的精确有限差分场与误差热力图，以及 Hard-BC 如何从根本消除 Soft-BC 梯度病态（`78.4% -> 3.72%`, `BC=0.000000 K`）。 |
| [`fig05_gpu_precision_compile_bench.png`](figures/fig05_gpu_precision_compile_bench.png) | **NVIDIA L4 加速矩阵与精度漂移审计**：直观呈现小批次（`FP32 compile` 最优）与大批次（`BF16 compile` 达 `2.52x–4.27x`）的拐点切换、显存收益，以及 BF16 对一阶力（`4.14 meV/Å`）和二阶拉普拉斯（`2.28%`）的真实精度代价。 |

---

## 三、面试官最可能连环追问的 10 个深挖题（基于真实代码答法）

### Q1. 为什么直接受力头（Direct-Force Head）也是精确 $SE(3)$ 等变的，却在 NVE 分子动力学里能量漂移了 13.3 倍？
- **基于真实代码的答法**：在 `src/phys_bench/models/mlip.py` 中，`direct_force_head` 对每个原子的等变矢量通道 `v_i (B,N,3,D)` 做无偏置线性组合，因此满足 $\mathbf{F}(Q\mathbf{R}+\mathbf{t}) = Q\mathbf{F}(\mathbf{R})$（实测 `0.00404 meV/Å`，与守恒型完全相同）。但 **$SE(3)$ 等变并不等价于保守场**！只有梯度场 $\mathbf{F} = -\nabla_{\mathbf{R}} E$ 才保证旋度恒为零（$\nabla \times \mathbf{F} = \mathbf{0}$）且平移不变标量能量的梯度和满足牛顿第三定律（$\sum_i \mathbf{F}_i = -\nabla_{\mathbf{t}} E = \mathbf{0}$）。我们的 `audit_physics_conservation` 直接对原子 0 绕 `0.04 Å` 闭合方环积分 $\oint \mathbf{F}\cdot d\mathbf{r}$，实测直接受力头存在 `0.574 meV` 非零闭环做功（守恒型的 `375x`）且总净力达 `191.24 meV/Å`，在辛积分 Velocity-Verlet 推进 500 步时持续注入非物理净功，导致总能漂移 `5.32 meV/atom`（最大偏移 `11.42 meV/atom`）。

### Q2. 为什么同样是守恒型（`F = -∇E`），`energy_only_full` 的 NVE 能量漂移（14.25 meV/at）反而比非守恒的 `direct_full` 还大？
- **基于真实代码的答法**：这是非常敏锐的物理细节！看 `reports/P3_BENCHMARK_REPORT.md` 第 2 节：`energy_only_full` 的闭环旋度做功（`0.00281 meV`）和牛顿第三定律（`0.00063 meV/Å`）确实是**严格守恒的**，但在缺乏 63 维力监督（`force_weight = 0`）的情况下，仅靠 2,000 个标量能量点拟合 21 原子 63 维势能面导致严重过拟合与高频崎岖曲率（`Force MAE = 437.93 meV/Å`）。当局部 Hessian 特征值过大时，辛积分步长 $\Delta t = 0.5\,\text{fs}$ 超出了 Velocity-Verlet 的离散稳定性边界 $\omega_{\max}\Delta t < 2$，因此产生离散时间截断漂移！这说明**解析保守性是 NVE 稳定的必要条件，而非充分条件——必须同时有平滑、准确的力场曲率。**

### Q3. 你的截断包络函数为什么用 5 阶多项式 $1 - 6u^5 + 15u^4 - 10u^3$，而不是普通余弦截断 $\frac{1}{2}(1+\cos\pi u)$？
- **基于真实代码的答法**：在 `src/phys_bench/models/mlip.py` 的 `SmoothPolynomialCutoff` 中，5 阶多项式在 $u = r/r_c = 1$ 处同时满足 $f(1) = f'(1) = f''(1) = 0$（$C^2$ 连续），而余弦截断只有 $C^1$ 连续（二阶导在 $r_c$ 处跳变）。对于保守型 MLIP，训练时 `loss_f = MSE(-∇E, F_DFT)` 的反向传播需要计算能量对坐标与权重的**混合二阶导**，且分子动力学中原子进出 `5.0 Å` 截断球壳时二阶导连续能彻底消除势能面力导数跳变带来的 Verlet 能量抖动。同理，激活函数全部采用 $C^\infty$ 光滑的 `SiLU` 而非 `ReLU`，矢量模长也加了平滑 $\sqrt{\|\mathbf{v}\|^2 + 10^{-8}}$ 防止零点不可微。

### Q4. Uracil（含 N）和 Aspirin（不含 N）原子数与化学式不同，迁移微调是怎么做到零维度冲突且稳定降误差的？
- **基于真实代码的答法**：两方面设计保证了跨分子零冲突迁移：① 我们的 `EquivariantMLIP` 是按原子序数嵌入（`nn.Embedding(max_z=16, hidden_dim=128)`）且所有径向基、消息传递层和逐原子能量读出 MLP 的参数完全与分子原子数 $N$ 无关（Uracil 12 原子、Aspirin 21 原子共享全部 `43` 个参数张量），两者共享大量 C-C / C-O / C-H / 芳香环化学环境；② 在 `src/phys_bench/data/md17.py` 中，每个分子的总能量都严格减去**各自训练集**的基准偏移 `e_ref`（Uracil `-11,279.40 eV`，Aspirin `-17,637.89 eV`），消除总电子能标差异；微调时将学习率减半（`1.2e-3 -> 6.0e-4`）防止破坏预训练径向滤波器，实测在仅 200 帧 Aspirin 上把 ID/OOD-Mild/OOD-Extreme 受力误差分别降低了 **11.7% / 13.6% / 13.4%**。

### Q5. 你的 OOD 测试集是怎么构造的？为什么高受力区会出现 `-32.21 meV/Å` 的系统性负偏置？
- **基于真实代码的答法**：为了杜绝伪造标签，在 `src/phys_bench/data/md17.py` 中直接按真实 MD17 Aspirin 211,762 帧的 DFT 势能做严格分位数切分：所有训练/验证/ID 测试仅采样自 `E ≤ P80`，而 `OOD-Mild`（`P80–P95`）和 `OOD-Extreme`（`≥ P99`）是真实存在的高能热涨落 DFT 构型。在 `src/phys_bench/physics/ood.py` 对 `52,500` 个测试原子受力按真实 `|F_DFT|` 分桶后发现，`|F| > 4.0 eV/Å` 处预测模长系统偏低 `-32.21 meV/Å`。这是因为 MSE 回归估计条件期望 $\mathbb{E}[\mathbf{F}|\mathbf{R}]$，在样本稀疏的极端高能尾部向中心收缩（Regression to the Mean / 业内称 "Force Softening"）。工程上可通过**高力样本重加权 + 物理 ZBL 短程排斥先验**（`E_ZBL + E_NN`）同时解决软化与压缩坍塌。

### Q6. 为什么 2D 半导体热 PINN 中 Soft-BC 误差高达 78.4%，而 Hard-BC 直接降到 3.72%？
- **基于真实代码的答法**：在 `src/phys_bench/models/thermal_pinn.py` 中，我们的任务是 **5 维参数化 PDE**（同时求解任意热点位置 `cx, cy` 与功耗倍率 `p`），而非单一固定源项。对于 Soft-BC（`loss = L_pde + 25 * L_bc`），在参数化高维域上，PDE 残差梯度（二阶导数主导）与强边界惩罚项在尺度与方向上剧烈竞争（即文献中的 Gradient Pathology），导致 Adam 在初期迅速把整张网络压向近零解来讨好 `L_bc`（从 `fig04` 右下角可见 Soft-BC 的 PDE loss 在 2,500 轮内几乎完全停滞，峰值温升误差高达 `20.3 K`）。而 Hard-BC 通过精确距离包络 $\Delta T = 16 x(1-x)y(1-y)\cdot 40\,\text{MLP}_\theta$ 从函数空间上**把所有不满足边界条件的解彻底剔除**，优化器 100% 专注最小化 PDE 残差，边界误差恒为 **`0.000000 K`** 且 `id_offset` 相对 L2 误差低至 **`1.65%`**。

### Q7. 为什么 Hard-BC PINN 在 `2.2x` 过载功耗 OOD 只有 `7.61%` 误差，而角落热点空间 OOD 却飙升到 `20.60%`？
- **基于真实代码的答法**：这背后是清晰的 PDE 物理结构差异！泊松方程 $-\nabla^2 u = p \cdot Q_0(x,y; c_x, c_y)$ 对功率倍率 $p$ 是**精确线性齐次**的，因此多层 `Tanh` 网络沿线性维度 $p$ 外推时较平滑（`7.61%`）；但当热点中心从训练域 `[0.30, 0.70]^2` 移至角落 `(0.18, 0.82)` 时，高斯热源与 $x=0, y=1$ 零温边界剧烈挤压，形成非对称的高曲率热边界层，该局部空间频谱从未在训练配点中出现，误差集中在角落热源峰区（见 `fig04` 右上误差热力图）。

### Q8. GPU 压测中为什么 `B=1` 和 `B=16` 时开启 `BF16 AMP Eager` 反而比 `FP32 Eager` 慢了 19%–27%？
- **基于真实代码的答法**：这是典型的 GPU 算子发射瓶颈（Kernel-Launch / CPU-Bound）现象！在 `B=1` 或 `B=16`、仅 21 个原子的轻量图上，单次 CUDA 矩阵乘耗时仅数十微秒，L4 的 Tensor Core 根本吃不饱；此时 `torch.amp.autocast` 在 Eager 模式下每层额外插入的 Python 类型派发与权重/激活 `fp32 <-> bf16` 转换核反而拉长了端到端延迟（`10.62 -> 13.02 ms`）。而 `fp32_compile` 通过 TorchInductor 将数十个碎小算子融合（Kernel Fusion）为极少 CUDA 核，直接消除发射开销，在 `B=1` 即实现 **`2.34x`** 加速（`4.54 ms`）且力漂移仅 **`0.0007 meV/Å`**。直到 `B >= 64` 进入算力与显存带宽受限区后，`bf16_amp_compile` 才全面胜出（`2.52x–4.27x` 加速、显存减半）。

### Q9. 同样开 BF16，为什么 PINN 场前向相对漂移仅 `0.57%`，而二阶拉普拉斯 `∇²u` 漂移却放大了 4 倍达到 `2.28%`？这对实际科研部署有什么指导？
- **基于真实代码的答法**：`bfloat16` 虽然指数位与 FP32 相同（8 bit，不易溢出），但尾数位只有 **7 bit**（机器精度 $\epsilon \approx 7.8 \times 10^{-3}$）。对函数值 $u$ 做一次自动微分求梯度（如 MLIP 的 $\mathbf{F} = -\nabla E$）会放大舍入噪声（实测 `4.14 meV/Å` 漂移），而 PINN 算子 $\nabla^2 u = \partial_{xx} u + \partial_{yy} u$ 做**二阶微分加减抵消**会进一步二次放大尾数截断误差（实测相对误差从 `0.57%` 飙至 `2.28%`）。工程准则：高通量虚拟筛选或场可视化可放心上 `BF16 + torch.compile` 拿 `3x–4x` 吞吐；而**长程 NVE 分子动力学或高精度二阶 PDE 残差求解必须保持 FP32（或 `FP32 torch.compile`）做能量/导数累积**。

### Q10. 你在 `torch.compile` 测 PINN 二阶拉普拉斯时遇到的 `donated_buffer` 报错是什么原理？怎么修？
- **基于真实代码的答法**：在 PyTorch 2.14 中，AOTAutograd/Inductor 默认开启 `torch._functorch.config.donated_buffer = True`，它在前向-一阶反向联合编译图里把不再使用的前向激活缓冲区直接原地复用（donate）给反向梯度以省显存。但 PINN 计算拉普拉斯需要在第一次 `autograd.grad` 时设置 `create_graph=True, retain_graph=True` 保留计算图以构建二阶反向图，这与原地覆盖缓冲区冲突，因此触发确定的 `RuntimeError`。修复非常明确：要么在编译作用域设置 `torch._functorch.config.donated_buffer = False`，要么用函数式 `torch.func.vmap(torch.func.hessian(...))` 组合编译。在压测脚本 `gpu_bench.py` 里我选择如实捕获记录该报错而非掩盖，正体现了生产级压测对边界条件的严谨性。
