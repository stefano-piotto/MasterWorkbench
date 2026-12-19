from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDIO_ROOT = PROJECT_ROOT.parent / "MolParetoBO-Studio"
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from molpareto.core import (
    SEED_SMILES,
    build_candidate_pool,
    evaluate_surrogate,
    is_pareto_efficient,
    run_notebook_workflow,
    validate_seed_frame,
)


def test_ready_seed_csv_matches_notebook_seed() -> None:
    frame = pd.read_csv(PROJECT_ROOT / "examples" / "pareto" / "ibuprofen_test_seed.csv")
    validated = validate_seed_frame(frame)
    reference = validate_seed_frame(pd.DataFrame({"name": ["Seed"], "smiles": [SEED_SMILES]}))
    assert validated.loc[0, "name"] == "Ibuprofen"
    assert validated.loc[0, "smiles"] == reference.loc[0, "smiles"]


def test_seed_file_validation_rejects_invalid_and_duplicate_smiles() -> None:
    invalid = pd.DataFrame({"name": ["Bad"], "smiles": ["not-a-smiles"]})
    try:
        validate_seed_frame(invalid)
    except ValueError as exc:
        assert "Invalid SMILES" in str(exc)
    else:
        raise AssertionError("Invalid SMILES was accepted")
    duplicated = pd.DataFrame(
        {"name": ["A", "B"], "smiles": [SEED_SMILES, SEED_SMILES]}
    )
    try:
        validate_seed_frame(duplicated)
    except ValueError as exc:
        assert "duplicate" in str(exc).lower()
    else:
        raise AssertionError("Duplicate seed molecules were accepted")


def test_pareto_dominance_contract() -> None:
    objectives = np.array([[1.0, 1.0], [0.5, 0.5], [1.1, 0.8], [0.8, 1.1]])
    assert is_pareto_efficient(objectives).tolist() == [True, False, True, True]


def test_surrogate_and_notebook_workflow_are_runnable() -> None:
    pool = build_candidate_pool(SEED_SMILES, generations=2, max_parents=4)
    evaluation = evaluate_surrogate(pool, random_state=7)
    assert set(evaluation["metrics"]["endpoint"]) == {"qed", "sa", "logp", "logs", "tox"}
    assert np.isfinite(evaluation["metrics"]["mae"]).all()
    result = run_notebook_workflow(
        SEED_SMILES,
        generations=2,
        max_parents=4,
        initial_size=8,
        iterations=2,
        batch_size=2,
        random_state=7,
    )
    assert len(result["history"]) == 3
    assert result["labelled"]["on_front"].any()
    assert not result["selections"].empty
