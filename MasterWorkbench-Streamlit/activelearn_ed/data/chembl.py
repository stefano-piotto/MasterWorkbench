from __future__ import annotations

import csv
import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..features import MOLECULE_DESCRIPTOR_COLUMNS, molecule_features_from_smiles, pki_from_ki_nm
from ..schemas import GenericSchema, Objective


CHEMBL_TARGET = "CHEMBL213"
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
STRUCTURE_POLICY_VERSION = "rdkit-fragment-parent-isomeric-v1"

SNAPSHOT_COLUMNS = (
    "activity_id",
    "assay_chembl_id",
    "document_chembl_id",
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "target_chembl_id",
    "target_organism",
    "target_type",
    "confidence_score",
    "data_validity_comment",
    "activity_comment",
)


@dataclass(frozen=True)
class ChEMBLBundle:
    curated: pd.DataFrame
    exclusions: pd.DataFrame
    manifest: dict
    schema: GenericSchema


def _request_json(url: str, timeout: int, max_retries: int) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            request = urllib.request.Request(
                url,
                headers={"Accept": "application/json", "User-Agent": "ActiveLearn-ED/0.3"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt + 1 < max_retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"ChEMBL request failed after {max_retries} attempts: {last_error}")


def _paged(resource: str, parameters: dict[str, object], timeout: int, max_retries: int) -> list[dict]:
    query = urllib.parse.urlencode(parameters)
    url = f"{CHEMBL_API}/{resource}.json?{query}"
    rows: list[dict] = []
    while url:
        payload = _request_json(url, timeout, max_retries)
        key = resource if resource.endswith("ies") else f"{resource}s"
        if resource == "activity":
            key = "activities"
        elif resource == "assay":
            key = "assays"
        rows.extend(payload.get(key, []))
        next_url = payload.get("page_meta", {}).get("next")
        url = urllib.parse.urljoin(CHEMBL_API + "/", next_url) if next_url else ""
    return rows


def extract_adrb1_snapshot(
    output_csv: str | Path,
    *,
    timeout: int = 30,
    max_retries: int = 3,
    page_size: int = 1000,
) -> dict:
    """Explicitly download and freeze a CHEMBL213 Ki snapshot; never called at app startup."""
    target_payload = _request_json(f"{CHEMBL_API}/target/{CHEMBL_TARGET}.json", timeout, max_retries)
    organism = target_payload.get("organism")
    target_type = target_payload.get("target_type")
    assays = _paged(
        "assay",
        {"target_chembl_id": CHEMBL_TARGET, "confidence_score": 9, "limit": page_size},
        timeout,
        max_retries,
    )
    assay_confidence = {
        str(row.get("assay_chembl_id")): row.get("confidence_score") for row in assays
    }
    activities = _paged(
        "activity",
        {"target_chembl_id": CHEMBL_TARGET, "standard_type": "Ki", "limit": page_size},
        timeout,
        max_retries,
    )
    flattened: list[dict[str, object]] = []
    for row in activities:
        assay_id = str(row.get("assay_chembl_id") or "")
        flattened.append(
            {
                "activity_id": row.get("activity_id"),
                "assay_chembl_id": assay_id,
                "document_chembl_id": row.get("document_chembl_id"),
                "molecule_chembl_id": row.get("molecule_chembl_id"),
                "canonical_smiles": row.get("canonical_smiles"),
                "standard_type": row.get("standard_type"),
                "standard_relation": row.get("standard_relation"),
                "standard_value": row.get("standard_value"),
                "standard_units": row.get("standard_units"),
                "target_chembl_id": row.get("target_chembl_id") or CHEMBL_TARGET,
                "target_organism": row.get("target_organism") or organism,
                "target_type": row.get("target_type") or target_type,
                "confidence_score": assay_confidence.get(assay_id),
                "data_validity_comment": row.get("data_validity_comment"),
                "activity_comment": row.get("activity_comment"),
            }
        )
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(flattened, columns=SNAPSHOT_COLUMNS)
    frame.to_csv(output, index=False, quoting=csv.QUOTE_MINIMAL)
    release = "undetermined"
    try:
        status = _request_json(f"{CHEMBL_API}/status.json", timeout, max_retries)
        release = str(status.get("chembl_db_version") or status.get("chembl_version") or release)
    except RuntimeError:
        pass
    manifest = {
        "target": CHEMBL_TARGET,
        "release": release,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "activity_parameters": {"target_chembl_id": CHEMBL_TARGET, "standard_type": "Ki"},
        "assay_parameters": {"target_chembl_id": CHEMBL_TARGET, "confidence_score": 9},
        "api_base": CHEMBL_API,
        "raw_rows": len(frame),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "snapshot": str(output),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def _standardize_smiles(smiles: str) -> tuple[str, str] | tuple[None, str]:
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None, "invalid_smiles"
    fragments = Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=True)
    heavy = sorted((fragment.GetNumHeavyAtoms() for fragment in fragments), reverse=True)
    if len(heavy) > 1 and heavy[1] >= max(2, 0.5 * heavy[0]):
        return None, "ambiguous_multifragment_mixture"
    try:
        parent = rdMolStandardize.FragmentParent(molecule)
        parent = rdMolStandardize.Uncharger().uncharge(parent)
        Chem.SanitizeMol(parent)
    except Exception:
        return None, "standardization_failed"
    standardized = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True)
    if not standardized:
        return None, "empty_standardized_structure"
    return standardized, ""


def _murcko_group(smiles: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    molecule = Chem.MolFromSmiles(smiles)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=True)
    if scaffold:
        return scaffold
    digest = hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:20]
    return f"ACYCLIC::{digest}"


def load_adrb1_snapshot(snapshot_csv: str | Path | bytes) -> ChEMBLBundle:
    if isinstance(snapshot_csv, bytes):
        payload = snapshot_csv
    else:
        payload = Path(snapshot_csv).read_bytes()
    try:
        raw = pd.read_csv(io.BytesIO(payload))
    except Exception as exc:
        raise ValueError(f"Cannot read ChEMBL snapshot: {exc}") from exc
    missing = sorted(set(SNAPSHOT_COLUMNS).difference(raw.columns))
    if missing:
        raise ValueError(f"ChEMBL snapshot is missing required columns: {', '.join(missing)}")
    accepted: list[dict[str, object]] = []
    excluded: list[dict[str, object]] = []
    for index, row in raw.iterrows():
        reason = ""
        value = pd.to_numeric(pd.Series([row.get("standard_value")]), errors="coerce").iloc[0]
        confidence = pd.to_numeric(pd.Series([row.get("confidence_score")]), errors="coerce").iloc[0]
        if str(row.get("standard_type", "")).strip().casefold() != "ki":
            reason = "not_Ki"
        elif str(row.get("standard_units", "")).strip().casefold() != "nm":
            reason = "units_not_nM"
        elif str(row.get("standard_relation", "")).strip() != "=":
            reason = "censored_or_non_equality"
        elif not np.isfinite(value) or float(value) <= 0:
            reason = "invalid_nonpositive_Ki"
        elif str(row.get("target_chembl_id", "")).strip() != CHEMBL_TARGET:
            reason = "wrong_target"
        elif str(row.get("target_organism", "")).strip().casefold() != "homo sapiens":
            reason = "non_human_target"
        elif str(row.get("target_type", "")).strip().casefold() != "single protein":
            reason = "target_not_single_protein"
        elif not np.isfinite(confidence) or int(confidence) != 9:
            reason = "confidence_not_9"
        if reason:
            excluded.append({"row": int(index) + 2, "activity_id": row.get("activity_id"), "reason": reason})
            continue
        standardized, structure_reason = _standardize_smiles(str(row.get("canonical_smiles", "")))
        if standardized is None:
            excluded.append(
                {"row": int(index) + 2, "activity_id": row.get("activity_id"), "reason": structure_reason}
            )
            continue
        accepted.append(
            {
                **row.to_dict(),
                "standardized_smiles": standardized,
                "Ki_nM": float(value),
                "pKi": pki_from_ki_nm(float(value)),
            }
        )
    accepted_frame = pd.DataFrame(accepted)
    if accepted_frame.empty:
        raise ValueError("No ChEMBL rows satisfy the ADRB1 Ki curation contract.")
    rows: list[dict[str, object]] = []
    for structure, group in accepted_frame.groupby("standardized_smiles", sort=True):
        values = group["pKi"].to_numpy(dtype=float)
        molecule_id = f"adrb1-{len(rows) + 1:05d}"
        rows.append(
            {
                "molecule_id": molecule_id,
                "standardized_smiles": structure,
                "pKi": float(np.median(values)),
                "measurement_count": len(values),
                "pKi_min": float(values.min()),
                "pKi_max": float(values.max()),
                "pKi_range": float(values.max() - values.min()),
                "molecule_chembl_ids": ";".join(sorted(set(group["molecule_chembl_id"].dropna().astype(str)))),
                "activity_ids": ";".join(sorted(set(group["activity_id"].dropna().astype(str)))),
                "assay_chembl_ids": ";".join(sorted(set(group["assay_chembl_id"].dropna().astype(str)))),
                "document_chembl_ids": ";".join(sorted(set(group["document_chembl_id"].dropna().astype(str)))),
                "scaffold": _murcko_group(structure),
            }
        )
    curated = pd.DataFrame(rows)
    descriptors, fingerprints = molecule_features_from_smiles(curated["standardized_smiles"])
    for column in MOLECULE_DESCRIPTOR_COLUMNS:
        curated[column] = descriptors[column].to_numpy()
    curated["fingerprint"] = list(fingerprints)
    manifest = {
        "target": CHEMBL_TARGET,
        "source": "frozen_snapshot",
        "snapshot_sha256": hashlib.sha256(payload).hexdigest(),
        "curated_at": datetime.now(timezone.utc).isoformat(),
        "structure_policy": STRUCTURE_POLICY_VERSION,
        "structure_policy_notes": (
            "RDKit parse; reject comparable multi-fragment mixtures; FragmentParent; Uncharger; "
            "canonical isomeric SMILES; stereochemistry retained; no name-based merging."
        ),
        "raw_rows": len(raw),
        "accepted_measurements": len(accepted_frame),
        "unique_structures": len(curated),
        "excluded_rows": len(excluded),
        "exclusion_counts": pd.Series([row["reason"] for row in excluded]).value_counts().to_dict(),
        "discordant_structures": int((curated["pKi_range"] > 1.0).sum()),
        "model_features": list(MOLECULE_DESCRIPTOR_COLUMNS),
        "diversity": {"kind": "Morgan", "radius": 2, "bits": 2048, "metric": "1-Tanimoto"},
    }
    schema = GenericSchema(
        id_column="molecule_id",
        endpoint_column="pKi",
        numeric_features=MOLECULE_DESCRIPTOR_COLUMNS,
        objective=Objective.MAXIMIZE,
        endpoint_unit="pKi",
        group_column="scaffold",
    )
    return ChEMBLBundle(
        curated=curated,
        exclusions=pd.DataFrame(excluded, columns=["row", "activity_id", "reason"]),
        manifest=manifest,
        schema=schema,
    )
