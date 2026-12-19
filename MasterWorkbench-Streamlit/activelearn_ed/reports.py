from __future__ import annotations

import html
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import RepeatedBenchmarkResult


def software_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in (
        "streamlit",
        "pandas",
        "numpy",
        "scikit-learn",
        "scipy",
        "matplotlib",
        "altair",
        "openpyxl",
        "rdkit",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def write_repeated_benchmark_report(
    result: RepeatedBenchmarkResult,
    output_directory: str | Path,
    *,
    title: str,
    limitations: list[str] | None = None,
) -> Path:
    import matplotlib.pyplot as plt

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    result.curves.to_csv(output / "curves_long.csv", index=False)
    result.acquisitions.to_csv(output / "acquisitions_long.csv", index=False)
    result.splits.to_csv(output / "splits.csv", index=False)
    result.paired_summary.to_csv(output / "paired_aulc_summary.csv", index=False)
    manifest = {**result.manifest, "software_versions": software_versions()}
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    figure, axis = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    grouped = result.curves.groupby(["policy", "n_observed"])["mae"]
    summary = grouped.agg(
        mean="mean",
        q10=lambda values: np.quantile(values, 0.1),
        q90=lambda values: np.quantile(values, 0.9),
    ).reset_index()
    for policy, current in summary.groupby("policy"):
        current = current.sort_values("n_observed")
        line = axis.plot(current["n_observed"], current["mean"], label=policy)[0]
        axis.fill_between(
            current["n_observed"],
            current["q10"],
            current["q90"],
            color=line.get_color(),
            alpha=0.13,
        )
    axis.set_title(title)
    axis.set_xlabel("Observed labels, including the initial 20")
    axis.set_ylabel("MAE on independent H")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    figure.savefig(output / "mae_curves.png", dpi=300)
    figure.savefig(output / "mae_curves.svg")
    plt.close(figure)

    limits = limitations or []
    rows = result.paired_summary.to_html(index=False, border=0, classes="results")
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#172033}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:.55rem;border-bottom:1px solid #d8dee8;text-align:right}}
th:first-child,td:first-child{{text-align:left}}.notice{{padding:1rem;background:#fff7ed;border-left:4px solid #ed7d31}}</style></head>
<body><h1>{html.escape(title)}</h1>
<p class="notice">Retrospective methodological benchmark. Predictive dispersion is not a calibrated confidence interval and does not establish pharmaceutical or clinical success.</p>
<h2>Paired AULC results</h2>{rows}
<h2>MAE curves</h2><img src="mae_curves.svg" alt="MAE curves" style="max-width:100%">
<h2>Configuration</h2><pre>{html.escape(json.dumps(manifest, indent=2))}</pre>
<h2>Limitations</h2><ul>{''.join(f'<li>{html.escape(item)}</li>' for item in limits) or '<li>None supplied.</li>'}</ul>
</body></html>"""
    report_path = output / "report.html"
    report_path.write_text(report, encoding="utf-8")
    return report_path
