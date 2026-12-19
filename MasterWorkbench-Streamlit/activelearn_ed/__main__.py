from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import run_quick_benchmark, run_repeated_benchmark
from .campaign import CampaignService
from .data.chembl import extract_adrb1_snapshot, load_adrb1_snapshot
from .data.plga import load_plga_v2, run_plga_retrospective_demo, write_plga_manifest
from .program import ProgramService
from .reports import write_repeated_benchmark_report
from .schemas import EnsembleConfig, GenericSchema, Objective


def _columns(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m activelearn_ed")
    subcommands = parser.add_subparsers(dest="command", required=True)

    listing = subcommands.add_parser("list-campaigns", help="List generic campaigns")
    listing.add_argument("--database", default="runtime/activelearn_ed.sqlite")
    listing.add_argument("--storage", default="runtime/campaigns")

    programs = subcommands.add_parser("list-programs", help="List linked pharmaceutical programs")
    programs.add_argument("--database", default="runtime/activelearn_ed.sqlite")

    quick = subcommands.add_parser("quick-benchmark", help="Run a one-seed generic preview")
    quick.add_argument("--input", required=True)
    quick.add_argument("--id", required=True)
    quick.add_argument("--endpoint", required=True)
    quick.add_argument("--numeric", default="")
    quick.add_argument("--categorical", default="")
    quick.add_argument("--group")
    quick.add_argument("--objective", choices=["maximize", "minimize"], default="maximize")
    quick.add_argument("--seed", type=int, default=42)
    quick.add_argument("--initial-size", type=int, default=20)
    quick.add_argument("--new-labels", type=int, default=15)
    quick.add_argument("--batch-size", type=int, default=5)
    quick.add_argument("--output", default="runtime/quick_benchmark")

    plga = subcommands.add_parser("plga-audit", help="Validate and curate the five PLGA V2 files")
    plga.add_argument("--source", required=True, help="Directory or official ZIP")
    plga.add_argument("--output", default="runtime/plga_v2_audit")

    demo = subcommands.add_parser("plga-demo", help="Run the real 20 + 5 + 5 PLGA simulation")
    demo.add_argument("--source", required=True)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--group-by", choices=["drug", "study"], default="drug")
    demo.add_argument("--output", default="runtime/plga_demo")

    extract = subcommands.add_parser("chembl-extract", help="Explicitly freeze a CHEMBL213 Ki snapshot")
    extract.add_argument("--output", required=True)
    extract.add_argument("--timeout", type=int, default=30)
    extract.add_argument("--retries", type=int, default=3)

    curate = subcommands.add_parser("chembl-curate", help="Curate an offline CHEMBL213 snapshot")
    curate.add_argument("--snapshot", required=True)
    curate.add_argument("--output", default="runtime/chembl_adrb1")

    full = subcommands.add_parser("full-benchmark", help="Run paired repeated PLGA or ChEMBL benchmark")
    full.add_argument("--domain", choices=["plga", "chembl"], required=True)
    full.add_argument("--source", required=True)
    full.add_argument("--output", required=True)
    full.add_argument("--seeds", type=int, default=20)
    full.add_argument("--new-labels", type=int, default=150)
    full.add_argument("--models", type=int, default=10)
    full.add_argument("--trees", type=int, default=100)
    full.add_argument("--threshold", type=float)
    full.add_argument("--threshold-provenance")
    return parser


def _write_quick(result, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    result.curves.to_csv(output / "curves.csv", index=False)
    result.acquisitions.to_csv(output / "acquisitions.csv", index=False)
    result.split.to_csv(output / "split.csv", index=False)


def main() -> int:
    args = _parser().parse_args()
    if args.command == "list-campaigns":
        campaigns = CampaignService(args.database, args.storage).list_campaigns()
        print(campaigns.to_string(index=False) if not campaigns.empty else "No campaigns found.")
        return 0
    if args.command == "list-programs":
        programs = ProgramService(args.database).list_programs()
        print(programs.to_string(index=False) if not programs.empty else "No programs found.")
        return 0
    if args.command == "plga-audit":
        bundle = load_plga_v2(args.source)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        bundle.curated.to_csv(output / "plga_v2_curated.csv", index=False)
        bundle.benchmark.to_csv(output / "plga_v2_benchmark.csv", index=False)
        bundle.issues.to_csv(output / "plga_v2_issues.csv", index=False)
        write_plga_manifest(bundle, output / "manifest.json")
        print(f"Validated {len(bundle.curated)} PLGA V2 rows; audit written to {output.resolve()}")
        return 0
    if args.command == "plga-demo":
        bundle = load_plga_v2(args.source)
        result = run_plga_retrospective_demo(bundle, seed=args.seed, group_by=args.group_by)
        output = Path(args.output)
        _write_quick(result, output)
        (output / "notice.txt").write_text(
            "Retrospective simulation on real PLGA V2 labels; not a prospective experimental result.\n",
            encoding="utf-8",
        )
        print(f"PLGA two-batch simulation written to {output.resolve()}")
        return 0
    if args.command == "chembl-extract":
        manifest = extract_adrb1_snapshot(args.output, timeout=args.timeout, max_retries=args.retries)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.command == "chembl-curate":
        bundle = load_adrb1_snapshot(args.snapshot)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        bundle.curated.drop(columns="fingerprint").to_csv(output / "adrb1_curated.csv", index=False)
        np.savez_compressed(
            output / "morgan_fingerprints.npz",
            ids=bundle.curated["molecule_id"].to_numpy(),
            fingerprints=np.vstack(bundle.curated["fingerprint"]),
        )
        bundle.exclusions.to_csv(output / "exclusions.csv", index=False)
        (output / "manifest.json").write_text(
            json.dumps(bundle.manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Curated {len(bundle.curated)} ADRB1 structures; output written to {output.resolve()}")
        return 0
    if args.command == "full-benchmark":
        if args.domain == "plga":
            bundle = load_plga_v2(args.source)
            frame, schema, distance = bundle.benchmark, bundle.schema_by_drug, "gower"
            title = "PLGA V2 · EE (%) · paired retrospective benchmark"
            limits = ["EE is not equivalent to release, stability, safety or clinical efficacy."]
        else:
            bundle = load_adrb1_snapshot(args.source)
            frame, schema, distance = bundle.curated, bundle.schema, "tanimoto"
            title = "ChEMBL ADRB1 · pKi · paired retrospective benchmark"
            limits = ["Binding affinity does not establish mechanism or in-vivo efficacy."]
        result = run_repeated_benchmark(
            frame,
            schema,
            seeds=tuple(range(args.seeds)),
            max_new_labels=args.new_labels,
            ensemble_config=EnsembleConfig(n_models=args.models, trees_per_model=args.trees),
            distance_kind=distance,
            mae_threshold=args.threshold,
            threshold_provenance=args.threshold_provenance,
        )
        report = write_repeated_benchmark_report(result, args.output, title=title, limitations=limits)
        print(f"Repeated benchmark report written to {report.resolve()}")
        return 0

    input_path = Path(args.input)
    frame = pd.read_excel(input_path) if input_path.suffix.lower() == ".xlsx" else pd.read_csv(input_path)
    schema = GenericSchema(
        id_column=args.id,
        endpoint_column=args.endpoint,
        numeric_features=_columns(args.numeric),
        categorical_features=_columns(args.categorical),
        group_column=args.group,
        objective=Objective(args.objective),
    )
    result = run_quick_benchmark(
        frame,
        schema,
        seed=args.seed,
        initial_size=args.initial_size,
        max_new_labels=args.new_labels,
        batch_size=args.batch_size,
        ensemble_config=EnsembleConfig(seed=args.seed),
    )
    output = Path(args.output)
    _write_quick(result, output)
    print(f"Preview benchmark written to {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
