import numpy as np

from molpareto.core import (
    SEED_SMILES,
    build_candidate_pool,
    is_pareto_efficient,
    run_active_loop,
    score_smiles,
)


def test_seed_scores_match_project_ranges():
    score = score_smiles(SEED_SMILES)
    assert 0.80 < score["qed"] < 0.84
    assert 2.0 < score["sa"] < 2.4
    assert 2.8 < score["logp"] < 3.3
    assert score["tox"] == 0.0


def test_pareto_mask_marks_only_non_dominated_points():
    objectives = np.array([[1.0, 1.0], [0.5, 0.5], [1.1, 0.8], [0.8, 1.1]])
    assert is_pareto_efficient(objectives).tolist() == [True, False, True, True]


def test_candidate_generation_is_unique_and_keeps_seed():
    pool = build_candidate_pool(SEED_SMILES, generations=1)
    assert len(pool) > 5
    assert pool["smiles"].is_unique
    assert (pool["mutation"] == "SEED").sum() == 1


def test_candidate_generation_supports_twenty_generations():
    pool = build_candidate_pool(
        SEED_SMILES,
        generations=20,
        max_parents=1,
        qed_min=0.0,
        mw_min=80,
        mw_max=650,
    )
    assert pool["generation"].max() == 20
    assert pool["smiles"].is_unique


def test_active_loop_returns_front_and_history():
    pool = build_candidate_pool(SEED_SMILES, generations=2, max_parents=4)
    result = run_active_loop(pool, initial_size=8, iterations=2, batch_size=2)
    assert len(result["history"]) == 3
    assert result["labelled"]["on_front"].any()
    assert len(result["labelled"]) >= 10
