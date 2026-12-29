#!/usr/bin/env python3
"""Generate publication-grade P3 figures and markdown report from verified JSON metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from phys_bench.report.figures import generate_p3_figures, render_p3_markdown
from phys_bench.utils import load_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p3_l4_bench.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    reports_dir = Path(cfg["reports_dir"])
    metrics_dir = reports_dir / "metrics"
    figures_dir = reports_dir / "figures"

    mlip_summary = load_json(metrics_dir / "mlip_suite_summary.json")
    pinn_summary = load_json(metrics_dir / "pinn_suite_summary.json")
    gpu_summary = load_json(metrics_dir / "gpu_bench_summary.json")

    figs = generate_p3_figures(mlip_summary, pinn_summary, gpu_summary, figures_dir)
    md = render_p3_markdown(mlip_summary, pinn_summary, gpu_summary)
    md_path = reports_dir / "P3_BENCHMARK_REPORT.md"
    md_path.write_text(md, encoding="utf-8")

    print(f"[Reports] Generated {len(figs)} figures: {[p.name for p in figs]}")
    print(f"[Reports] Generated markdown report -> {md_path}")


if __name__ == "__main__":
    main()
