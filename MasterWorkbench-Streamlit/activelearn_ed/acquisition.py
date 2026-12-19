from __future__ import annotations

import numpy as np
import pandas as pd

from .distance import DistanceSpec
from .schemas import AcquisitionWeights, Objective


def minmax_normalize(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    result = np.zeros_like(array, dtype=float)
    finite = np.isfinite(array)
    if not finite.any():
        return result
    low = float(array[finite].min())
    high = float(array[finite].max())
    if high - low <= 1e-15:
        return result
    result[finite] = (array[finite] - low) / (high - low)
    return result


def greedy_acquisition(
    candidate_ids: pd.Series,
    candidate_features: pd.DataFrame,
    labelled_features: pd.DataFrame,
    mean: np.ndarray,
    uncertainty: np.ndarray,
    distance_spec: DistanceSpec,
    weights: AcquisitionWeights,
    batch_size: int = 5,
    objective: Objective = Objective.MAXIMIZE,
    iteration: int = 1,
) -> pd.DataFrame:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    ids = candidate_ids.astype(str).reset_index(drop=True)
    features = candidate_features.reset_index(drop=True)
    mean = np.asarray(mean, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    if not (len(ids) == len(features) == len(mean) == len(uncertainty)):
        raise ValueError("Candidate IDs, features and predictions must have equal length.")
    remaining = list(range(len(ids)))
    references = labelled_features.reset_index(drop=True).copy()
    selected_rows: list[dict[str, float | int | str]] = []
    predicted_utility = mean if objective == Objective.MAXIMIZE else -mean

    for order in range(1, min(batch_size, len(remaining)) + 1):
        current_features = features.iloc[remaining].reset_index(drop=True)
        diversity = distance_spec.min_distances(current_features, references)
        eligible_mask = np.isfinite(diversity) & np.isfinite(mean[remaining]) & np.isfinite(uncertainty[remaining])
        eligible_positions = np.flatnonzero(eligible_mask)
        if eligible_positions.size == 0:
            break
        eligible_indices = [remaining[position] for position in eligible_positions]
        eligible_diversity = diversity[eligible_positions]
        norm_u = minmax_normalize(uncertainty[eligible_indices])
        norm_d = minmax_normalize(eligible_diversity)
        norm_p = minmax_normalize(predicted_utility[eligible_indices])
        scores = (
            weights.uncertainty * norm_u
            + weights.diversity * norm_d
            + weights.predicted * norm_p
        )
        ranking = sorted(
            range(len(eligible_indices)),
            key=lambda position: (-float(scores[position]), ids.iloc[eligible_indices[position]]),
        )
        winner_position = ranking[0]
        winner = eligible_indices[winner_position]
        selected_rows.append(
            {
                "object_id": ids.iloc[winner],
                "iteration": iteration,
                "reservation_order": order,
                "mu": float(mean[winner]),
                "u": float(uncertainty[winner]),
                "diversity": float(eligible_diversity[winner_position]),
                "norm_u": float(norm_u[winner_position]),
                "norm_d": float(norm_d[winner_position]),
                "norm_p": float(norm_p[winner_position]),
                "score": float(scores[winner_position]),
            }
        )
        references = pd.concat([references, features.iloc[[winner]]], ignore_index=True)
        remaining.remove(winner)
    return pd.DataFrame(selected_rows)


def random_acquisition(candidate_ids: pd.Series, batch_size: int, seed: int, iteration: int = 1) -> pd.DataFrame:
    ids = candidate_ids.astype(str).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(ids), size=min(batch_size, len(ids)), replace=False)
    rows = [
        {
            "object_id": ids.iloc[index],
            "iteration": iteration,
            "reservation_order": order,
            "mu": np.nan,
            "u": np.nan,
            "diversity": np.nan,
            "norm_u": np.nan,
            "norm_d": np.nan,
            "norm_p": np.nan,
            "score": np.nan,
        }
        for order, index in enumerate(selected, start=1)
    ]
    return pd.DataFrame(rows)

