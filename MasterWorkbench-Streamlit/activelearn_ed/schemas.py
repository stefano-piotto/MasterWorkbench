from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Objective(StrEnum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class CampaignMode(StrEnum):
    RETROSPECTIVE_BENCHMARK = "benchmark_retrospective"
    RETROSPECTIVE_DEMO = "demonstration_retrospective"
    PROSPECTIVE = "prospective_campaign"


class BatchStatus(StrEnum):
    PROPOSED = "proposed"
    BOOKED = "booked"
    MEASURED = "measured"
    CANCELLED = "cancelled"
    CLOSED_PARTIAL = "closed_partial"


@dataclass(frozen=True)
class AcquisitionWeights:
    uncertainty: float = 0.4
    diversity: float = 0.4
    predicted: float = 0.2

    def __post_init__(self) -> None:
        values = (self.uncertainty, self.diversity, self.predicted)
        if any(value < 0 for value in values):
            raise ValueError("Acquisition weights must be non-negative.")
        if abs(sum(values) - 1.0) > 1e-9:
            raise ValueError("Acquisition weights must sum to 1.")

    def as_dict(self) -> dict[str, float]:
        return {
            "uncertainty": self.uncertainty,
            "diversity": self.diversity,
            "predicted": self.predicted,
        }


DEFAULT_POLICIES: dict[str, AcquisitionWeights | None] = {
    "Random": None,
    "Uncertainty": AcquisitionWeights(1.0, 0.0, 0.0),
    "Diversity": AcquisitionWeights(0.0, 1.0, 0.0),
    "Exploitation": AcquisitionWeights(0.0, 0.0, 1.0),
    "Combined": AcquisitionWeights(0.4, 0.4, 0.2),
    "Balanced U/D": AcquisitionWeights(0.5, 0.5, 0.0),
    "Exploitation-heavy": AcquisitionWeights(0.2, 0.2, 0.6),
}


@dataclass(frozen=True)
class EnsembleConfig:
    n_models: int = 10
    trees_per_model: int = 100
    min_samples_leaf: int = 2
    max_features: float | str | None = 1.0
    n_jobs: int = -1
    seed: int = 42

    def __post_init__(self) -> None:
        if self.n_models < 2:
            raise ValueError("At least two independent forests are required for sample uncertainty.")
        if self.trees_per_model < 1:
            raise ValueError("trees_per_model must be positive.")
        if self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be positive.")


@dataclass(frozen=True)
class GenericSchema:
    id_column: str
    endpoint_column: str
    numeric_features: tuple[str, ...] = field(default_factory=tuple)
    categorical_features: tuple[str, ...] = field(default_factory=tuple)
    objective: Objective = Objective.MAXIMIZE
    endpoint_unit: str = ""
    group_column: str | None = None

    def __post_init__(self) -> None:
        if not self.id_column or not self.endpoint_column:
            raise ValueError("ID and endpoint columns are required.")
        features = (*self.numeric_features, *self.categorical_features)
        if not features:
            raise ValueError("At least one feature column is required.")
        if len(set(features)) != len(features):
            raise ValueError("Feature columns must be unique.")
        forbidden = {self.id_column, self.endpoint_column}
        if forbidden.intersection(features):
            raise ValueError("ID and endpoint cannot be model features.")
        if self.group_column and self.group_column in features:
            raise ValueError("Grouping columns cannot be model features.")

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return (*self.numeric_features, *self.categorical_features)

