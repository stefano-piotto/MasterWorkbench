from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.polys_core import (
    build_result_archive,
    contact_evolution,
    contact_matrices_from_distances,
    generate_synthetic_distances,
    lag_sensitivity,
    network_layout,
    numeric_tokens,
    pair_persistence,
    symbolize_tokens,
    turnover_series,
    validate_distance_table,
    validate_symbolic_sequences,
    analyze_trajectory,
)


def _synthetic_pipeline(permutations: int = 30) -> dict[str, object]:
    distances, sites = generate_synthetic_distances()
    contact_data = contact_matrices_from_distances(distances, cutoff_nm=0.55)
    persistence = pair_persistence(contact_data)
    nodes, edges = network_layout(persistence, threshold=0.25, all_sites=contact_data["sites"])
    tokens = numeric_tokens(contact_data)
    symbolic, thresholds = symbolize_tokens(tokens)
    validation = validate_symbolic_sequences(
        symbolic, n_permutations=permutations, random_state=42
    )
    return {
        "distance_table": distances,
        "site_map": sites,
        "contact_evolution": contact_evolution(distances, [0.45, 0.55, 0.65]),
        "pair_persistence": persistence,
        "network_nodes": nodes,
        "network_edges": edges,
        "turnover_series": turnover_series(contact_data),
        "lag_sensitivity": lag_sensitivity(contact_data, [1, 2, 5, 10, 20]),
        "numeric_tokens": tokens,
        "symbolic_sequences": symbolic,
        **validation,
        "symbol_thresholds": thresholds,
        "metadata": {"source": "test", "primary_cutoff_nm": 0.55},
    }


def test_synthetic_example_and_contacts_match_notebook_contract() -> None:
    distances, sites = generate_synthetic_distances()
    assert distances.shape == (1800, 5)
    assert len(sites) == 6
    assert distances["frame"].nunique() == 120

    contacts = contact_matrices_from_distances(distances, cutoff_nm=0.55)
    matrices = contacts["matrices"]
    assert matrices.shape == (120, 6, 6)
    assert np.array_equal(matrices, matrices.transpose(0, 2, 1))
    assert not np.diagonal(matrices, axis1=1, axis2=2).any()


def test_dynamic_tokens_symbols_and_null_validation_are_complete() -> None:
    result = _synthetic_pipeline()
    tokens = result["numeric_tokens"]
    symbolic = result["symbolic_sequences"]
    summary = result["validation_summary"].iloc[0]
    transition = result["transition_matrix"].set_index("From")

    assert len(tokens) == 6 * 119
    assert (tokens["degree"] == tokens["formed"] + tokens["persistent"]).all()
    assert set(symbolic["symbol"]).issubset(
        {"L_L", "L_M", "L_H", "M_L", "M_M", "M_H", "H_L", "H_M", "H_H"}
    )
    populated = transition.sum(axis=1) > 0
    assert np.allclose(transition.loc[populated].sum(axis=1), 1.0)
    assert summary["n_sites"] == 6
    assert summary["n_observations_per_site"] == 119
    assert len(result["null_distribution"]) == 30


def test_result_archive_contains_tables_and_manifest() -> None:
    archive = build_result_archive(_synthetic_pipeline(permutations=20))
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        names = set(bundle.namelist())
    assert "distance_table.csv" in names
    assert "symbolic_sequences.csv" in names
    assert "transition_matrix.csv" in names
    assert "validation_summary.csv" in names
    assert "analysis_manifest.json" in names


def test_distance_validation_rejects_incomplete_frames() -> None:
    distances, _ = generate_synthetic_distances(n_frames=12)
    incomplete = distances.drop(index=0).reset_index(drop=True)
    with pytest.raises(ValueError, match="complete site-pair set"):
        validate_distance_table(incomplete)

    duplicated = pd.concat([distances, distances.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="only once"):
        validate_distance_table(duplicated)


def test_real_mdanalysis_route_reads_multimodel_pdb() -> None:
    example = Path(__file__).resolve().parents[1] / "examples" / "polys" / "two_residue_trajectory.pdb"
    distances, sites = analyze_trajectory(
        example,
        selection="all",
        grouping="residues",
        use_pbc=False,
    )
    assert distances.shape == (3, 5)
    assert len(sites) == 2
    assert distances["distance_nm"].round(3).tolist() == [0.3, 0.7, 0.4]
