"""CPU smoke test for GPU inference benchmark harness & report figure/markdown generators."""

from __future__ import annotations

from pathlib import Path
import torch

from phys_bench.bench.gpu_bench import benchmark_mlip_inference, benchmark_pinn_inference
from phys_bench.models.mlip import EquivariantMLIP
from phys_bench.models.thermal_pinn import SemiconductorThermalPINN


def test_benchmark_harness_cpu_smoke(tmp_path: Path) -> None:
    device = torch.device("cpu")
    m_c = EquivariantMLIP(hidden_dim=16, n_rbf=8, n_interactions=1, cutoff=4.5, force_mode="conservative")
    m_d = EquivariantMLIP(hidden_dim=16, n_rbf=8, n_interactions=1, cutoff=4.5, force_mode="direct")
    R0 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    z0 = torch.tensor([8, 1, 1], dtype=torch.long)

    mlip_res = benchmark_mlip_inference(
        m_c, m_d, R0, z0, device, batch_sizes=[1, 4], warmup_iters=2, bench_iters=4
    )
    assert mlip_res["models"]["conservative_autograd"]["4"]["fp32_eager"]["status"] == "ok"
    assert mlip_res["models"]["direct_force_head"]["4"]["fp32_eager"]["throughput_structs_per_s"] > 0

    pinn = SemiconductorThermalPINN(hidden_dim=16, n_layers=3, bc_mode="hard")
    pinn_res = benchmark_pinn_inference(pinn, device, batch_sizes=[32], warmup_iters=2, bench_iters=4)
    assert pinn_res["workloads"]["field_forward"]["32"]["fp32_eager"]["status"] == "ok"
    assert pinn_res["workloads"]["laplacian_pde_residual"]["32"]["fp32_eager"]["status"] == "ok"
