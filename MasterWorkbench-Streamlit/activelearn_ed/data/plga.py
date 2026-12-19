from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from ..schemas import GenericSchema, Objective


PLGA_DATASET_ID = "sbjf5csrdm"
PLGA_VERSION = 2
PLGA_DOI = "10.17632/sbjf5csrdm.2"
PLGA_LICENSE = "CC BY 4.0"

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "NP_dataset.csv": (
        "polymer_MW",
        "LA/GA",
        "mol_MW",
        "mol_logP",
        "mol_TPSA",
        "mol_melting_point",
        "mol_Hacceptors",
        "mol_Hdonors",
        "mol_heteroatoms",
        "drug/polymer",
        "surfactant_concentration",
        "surfactant_HLB",
        "aqueous/organic",
        "pH",
        "solvent_polarity_index",
        "particle_size",
        "EE",
        "LC",
    ),
    "NP_dataset_formulations.csv": (
        "reference",
        "small_molecule_name",
        "surfactant_name",
        "solvent",
        "polymer_MW",
        "LA/GA",
        "drug/polymer",
        "surfactant_concentration",
        "aqueous/organic",
        "pH",
        "particle_size",
        "EE",
        "LC",
    ),
    "NP_dataset_small_molecules.csv": (
        "small_molecule_name",
        "canonical_SMILES",
        "mol_melting_point",
    ),
    "NP_dataset_solvents.csv": ("solvent", "solvent_polarity_index"),
    "NP_dataset_surfactants.csv": ("surfactant_name", "surfactant_HLB"),
}

PLGA_PRIMARY_FEATURES = (
    "polymer_MW",
    "LA/GA",
    "mol_MW",
    "mol_logP",
    "mol_TPSA",
    "mol_melting_point",
    "mol_Hacceptors",
    "mol_Hdonors",
    "mol_heteroatoms",
    "drug/polymer",
    "surfactant_concentration",
    "surfactant_HLB",
    "aqueous/organic",
    "pH",
    "solvent_polarity_index",
)

PLGA_POST_EXPERIMENT_COLUMNS = ("particle_size", "EE", "LC")
PLGA_GROUP_COLUMNS = ("small_molecule_name", "reference")


@dataclass(frozen=True)
class PLGABundle:
    curated: pd.DataFrame
    benchmark: pd.DataFrame
    issues: pd.DataFrame
    manifest: dict
    schema_by_drug: GenericSchema
    schema_by_study: GenericSchema


def _read_sources(source: str | Path | Mapping[str, bytes]) -> dict[str, bytes]:
    if isinstance(source, Mapping):
        files = {Path(name).name: payload for name, payload in source.items()}
    else:
        path = Path(source)
        if path.is_file() and path.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(path, "r") as archive:
                    files = {
                        Path(name).name: archive.read(name)
                        for name in archive.namelist()
                        if Path(name).name in REQUIRED_COLUMNS
                    }
            except zipfile.BadZipFile as exc:
                raise ValueError("The PLGA archive is not a valid ZIP file.") from exc
        elif path.is_dir():
            matches: dict[str, list[Path]] = {}
            for candidate in path.rglob("*.csv"):
                matches.setdefault(candidate.name, []).append(candidate)
            duplicated = [name for name, paths in matches.items() if name in REQUIRED_COLUMNS and len(paths) > 1]
            if duplicated:
                raise ValueError(f"Ambiguous duplicate PLGA files: {', '.join(sorted(duplicated))}")
            files = {
                name: paths[0].read_bytes()
                for name, paths in matches.items()
                if name in REQUIRED_COLUMNS
            }
        else:
            raise ValueError("PLGA source must be a directory, a ZIP archive or an in-memory file mapping.")
    missing = sorted(set(REQUIRED_COLUMNS).difference(files))
    if missing:
        raise ValueError(f"PLGA V2 bundle is incomplete; missing: {', '.join(missing)}")
    return {name: files[name] for name in REQUIRED_COLUMNS}


def _read_csv(name: str, payload: bytes) -> pd.DataFrame:
    try:
        frame = pd.read_csv(io.BytesIO(payload))
    except Exception as exc:
        raise ValueError(f"Cannot read {name}: {exc}") from exc
    actual = tuple(str(column) for column in frame.columns)
    expected = REQUIRED_COLUMNS[name]
    if actual != expected:
        raise ValueError(
            f"Unexpected columns in {name}. Expected {list(expected)}; found {list(actual)}."
        )
    return frame


def _numeric_equal(left: pd.Series, right: pd.Series) -> np.ndarray:
    a = pd.to_numeric(left, errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(right, errors="coerce").to_numpy(dtype=float)
    return np.isclose(a, b, rtol=1e-8, atol=1e-10, equal_nan=True)


def _normalized_key(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.casefold()


def load_plga_v2(source: str | Path | Mapping[str, bytes]) -> PLGABundle:
    """Validate and curate the five real PLGA V2 files without guessing their schema."""
    payloads = _read_sources(source)
    frames = {name: _read_csv(name, payload) for name, payload in payloads.items()}
    processed = frames["NP_dataset.csv"].copy()
    formulations = frames["NP_dataset_formulations.csv"].copy()
    molecules = frames["NP_dataset_small_molecules.csv"].copy()
    solvents = frames["NP_dataset_solvents.csv"].copy()
    surfactants = frames["NP_dataset_surfactants.csv"].copy()
    issues: list[dict[str, object]] = []

    if len(processed) != len(formulations):
        raise ValueError(
            "NP_dataset.csv and NP_dataset_formulations.csv do not have the same number of rows; "
            "row-wise provenance cannot be demonstrated."
        )
    shared = (
        "polymer_MW",
        "LA/GA",
        "drug/polymer",
        "surfactant_concentration",
        "aqueous/organic",
        "pH",
        "particle_size",
        "EE",
        "LC",
    )
    row_alignment = np.ones(len(processed), dtype=bool)
    for column in shared:
        row_alignment &= _numeric_equal(processed[column], formulations[column])
    if not row_alignment.all():
        bad = np.flatnonzero(~row_alignment)
        raise ValueError(
            "Processed/formulation row order is not demonstrably aligned; mismatches at rows "
            + ", ".join(str(int(index) + 2) for index in bad[:20])
        )

    for lookup, key, label in (
        (molecules, "small_molecule_name", "small molecule"),
        (solvents, "solvent", "solvent"),
        (surfactants, "surfactant_name", "surfactant"),
    ):
        normalized = _normalized_key(lookup[key])
        if normalized.duplicated().any():
            duplicates = lookup.loc[normalized.duplicated(keep=False), key].astype(str).unique()
            raise ValueError(f"Ambiguous {label} lookup keys: {', '.join(duplicates)}")

    curated = formulations.copy()
    curated.insert(0, "formulation_id", [f"plga2-{index:04d}" for index in range(1, len(curated) + 1)])
    curated = pd.concat(
        [curated.reset_index(drop=True), processed.drop(columns=list(shared)).reset_index(drop=True)],
        axis=1,
    )

    molecule_lookup = molecules.assign(_key=_normalized_key(molecules["small_molecule_name"]))
    solvent_lookup = solvents.assign(_key=_normalized_key(solvents["solvent"]))
    surfactant_lookup = surfactants.assign(_key=_normalized_key(surfactants["surfactant_name"]))
    curated["_molecule_key"] = _normalized_key(curated["small_molecule_name"])
    curated["_solvent_key"] = _normalized_key(curated["solvent"])
    curated["_surfactant_key"] = _normalized_key(curated["surfactant_name"])
    curated = curated.merge(
        molecule_lookup[["_key", "canonical_SMILES"]],
        left_on="_molecule_key",
        right_on="_key",
        how="left",
        validate="many_to_one",
    ).drop(columns="_key")
    curated = curated.merge(
        solvent_lookup[["_key", "solvent_polarity_index"]],
        left_on="_solvent_key",
        right_on="_key",
        how="left",
        suffixes=("", "_lookup"),
        validate="many_to_one",
    ).drop(columns="_key")
    curated = curated.merge(
        surfactant_lookup[["_key", "surfactant_HLB"]],
        left_on="_surfactant_key",
        right_on="_key",
        how="left",
        suffixes=("", "_lookup"),
        validate="many_to_one",
    ).drop(columns="_key")
    curated = curated.drop(columns=["_molecule_key", "_solvent_key", "_surfactant_key"])

    for column, label in (
        ("canonical_SMILES", "small_molecule_not_resolved"),
        ("solvent_polarity_index_lookup", "solvent_not_resolved"),
        ("surfactant_HLB_lookup", "surfactant_not_resolved"),
    ):
        missing = curated[column].isna()
        for index in np.flatnonzero(missing.to_numpy()):
            issues.append(
                {
                    "severity": "error",
                    "code": label,
                    "row": int(index) + 2,
                    "formulation_id": curated.iloc[index]["formulation_id"],
                    "message": f"No verified lookup value for {column}.",
                }
            )
    for original, lookup in (
        ("solvent_polarity_index", "solvent_polarity_index_lookup"),
        ("surfactant_HLB", "surfactant_HLB_lookup"),
    ):
        comparable = curated[original].notna() & curated[lookup].notna()
        if not _numeric_equal(curated.loc[comparable, original], curated.loc[comparable, lookup]).all():
            raise ValueError(f"Published processed values do not match the verified lookup for {original}.")
    curated = curated.drop(columns=["solvent_polarity_index_lookup", "surfactant_HLB_lookup"])

    for column in (*PLGA_PRIMARY_FEATURES, *PLGA_POST_EXPERIMENT_COLUMNS):
        curated[column] = pd.to_numeric(curated[column], errors="coerce")
    ee_valid = np.isfinite(curated["EE"]) & curated["EE"].between(0.0, 100.0)
    for index in np.flatnonzero((~ee_valid).to_numpy()):
        issues.append(
            {
                "severity": "error",
                "code": "invalid_EE",
                "row": int(index) + 2,
                "formulation_id": curated.iloc[index]["formulation_id"],
                "message": "EE is missing, non-finite or outside the documented 0–100% range.",
            }
        )

    duplicates = curated.duplicated(subset=list(PLGA_PRIMARY_FEATURES), keep=False)
    for index in np.flatnonzero(duplicates.to_numpy()):
        issues.append(
            {
                "severity": "warning",
                "code": "duplicate_pre_experiment_profile",
                "row": int(index) + 2,
                "formulation_id": curated.iloc[index]["formulation_id"],
                "message": "Another row has the same primary pre-experiment feature profile; rows are retained.",
            }
        )

    descriptor_missing = curated.loc[:, PLGA_PRIMARY_FEATURES].isna().sum()
    for column, count in descriptor_missing.items():
        if count:
            issues.append(
                {
                    "severity": "warning",
                    "code": "missing_predictor",
                    "row": None,
                    "formulation_id": None,
                    "message": f"{column} has {int(count)} missing values; imputation must be fitted on L only.",
                }
            )

    benchmark_columns = (
        "formulation_id",
        "small_molecule_name",
        "reference",
        "canonical_SMILES",
        *PLGA_PRIMARY_FEATURES,
        "EE",
    )
    benchmark = curated.loc[ee_valid, benchmark_columns].copy().reset_index(drop=True)
    file_manifest = {
        name: {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
            "rows": len(frames[name]),
            "columns": list(frames[name].columns),
        }
        for name, payload in payloads.items()
    }
    manifest = {
        "dataset": "Goren et al. PLGA nanoparticle formulations",
        "dataset_id": PLGA_DATASET_ID,
        "version": PLGA_VERSION,
        "doi": PLGA_DOI,
        "license": PLGA_LICENSE,
        "source_url": "https://data.mendeley.com/datasets/sbjf5csrdm/2",
        "curated_at": datetime.now(timezone.utc).isoformat(),
        "mapping": {
            "method": "row-wise alignment verified across nine shared numeric columns",
            "rows_checked": len(processed),
            "rows_aligned": int(row_alignment.sum()),
            "drug_group": "small_molecule_name",
            "study_group": "reference",
        },
        "primary_target": {"column": "EE", "unit": "%", "valid_range": [0, 100]},
        "primary_features": list(PLGA_PRIMARY_FEATURES),
        "forbidden_primary_predictors": [*PLGA_POST_EXPERIMENT_COLUMNS, *PLGA_GROUP_COLUMNS],
        "files": file_manifest,
        "curated_rows": len(curated),
        "benchmark_rows": len(benchmark),
        "issue_counts": pd.Series([item["code"] for item in issues]).value_counts().to_dict(),
    }
    schema_drug = GenericSchema(
        id_column="formulation_id",
        endpoint_column="EE",
        numeric_features=PLGA_PRIMARY_FEATURES,
        objective=Objective.MAXIMIZE,
        endpoint_unit="%",
        group_column="small_molecule_name",
    )
    schema_study = GenericSchema(
        id_column="formulation_id",
        endpoint_column="EE",
        numeric_features=PLGA_PRIMARY_FEATURES,
        objective=Objective.MAXIMIZE,
        endpoint_unit="%",
        group_column="reference",
    )
    issue_frame = pd.DataFrame(
        issues,
        columns=["severity", "code", "row", "formulation_id", "message"],
    )
    return PLGABundle(curated, benchmark, issue_frame, manifest, schema_drug, schema_study)


def write_plga_manifest(bundle: PLGABundle, path: str | Path) -> None:
    Path(path).write_text(json.dumps(bundle.manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def run_plga_retrospective_demo(
    bundle: PLGABundle,
    *,
    seed: int = 42,
    group_by: str = "drug",
    ensemble_config=None,
):
    """Run the required 20-initial + two-batch retrospective PLGA simulation."""
    from ..benchmark import run_quick_benchmark
    from ..schemas import EnsembleConfig

    schema = bundle.schema_by_drug if group_by == "drug" else bundle.schema_by_study
    return run_quick_benchmark(
        bundle.benchmark,
        schema,
        seed=seed,
        initial_size=20,
        max_new_labels=10,
        batch_size=5,
        policies=("Combined",),
        ensemble_config=ensemble_config or EnsembleConfig(seed=seed),
    )
