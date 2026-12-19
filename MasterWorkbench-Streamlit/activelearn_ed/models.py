from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .features import FittedFeatureEncoder, fit_feature_encoder
from .schemas import EnsembleConfig, GenericSchema


@dataclass
class FittedForestEnsemble:
    encoder: FittedFeatureEncoder
    models: list[RandomForestRegressor]
    config: EnsembleConfig

    def predict(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        matrix = self.encoder.transform(frame)
        predictions = np.vstack([model.predict(matrix) for model in self.models])
        mean = predictions.mean(axis=0)
        uncertainty = predictions.std(axis=0, ddof=1)
        return mean.astype(float), uncertainty.astype(float)


def fit_forest_ensemble(
    labelled: pd.DataFrame,
    schema: GenericSchema,
    config: EnsembleConfig | None = None,
) -> FittedForestEnsemble:
    config = config or EnsembleConfig()
    endpoint = pd.to_numeric(labelled[schema.endpoint_column], errors="coerce")
    valid = np.isfinite(endpoint)
    training = labelled.loc[valid].reset_index(drop=True)
    y = endpoint.loc[valid].to_numpy(dtype=float)
    minimum = max(4, 2 * config.min_samples_leaf)
    if len(training) < minimum:
        raise ValueError(
            f"At least {minimum} finite measured observations are required; found {len(training)}."
        )
    encoder = fit_feature_encoder(training, schema)
    matrix = encoder.transform(training)
    rng = np.random.default_rng(config.seed)
    models: list[RandomForestRegressor] = []
    for model_index in range(config.n_models):
        bootstrap_indices = rng.integers(0, len(training), size=len(training))
        model = RandomForestRegressor(
            n_estimators=config.trees_per_model,
            min_samples_leaf=config.min_samples_leaf,
            max_features=config.max_features,
            bootstrap=True,
            random_state=config.seed + model_index,
            n_jobs=config.n_jobs,
        )
        model.fit(matrix[bootstrap_indices], y[bootstrap_indices])
        models.append(model)
    return FittedForestEnsemble(encoder=encoder, models=models, config=config)

