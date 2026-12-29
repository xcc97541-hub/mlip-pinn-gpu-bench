#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/p3_l4_bench.yaml}"
echo "=== P3 Full Reproducible Pipeline (${CONFIG}) ==="
pytest -v
python scripts/01_download_md17.py --config "${CONFIG}"
python scripts/02_run_mlip_suite.py --config "${CONFIG}"
python scripts/03_run_pinn_suite.py --config "${CONFIG}"
python scripts/04_run_gpu_benchmark.py --config "${CONFIG}"
python scripts/05_generate_reports.py --config "${CONFIG}"
echo "=== P3 Pipeline Complete ==="
