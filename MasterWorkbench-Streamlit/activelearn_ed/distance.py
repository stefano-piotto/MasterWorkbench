from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


class DistanceSpec(Protocol):
    def min_distances(self, candidates: pd.DataFrame, references: pd.DataFrame) -> np.ndarray: ...


def tanimoto_distance(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=bool)
    b = np.asarray(right, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("Fingerprints must have the same shape.")
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    similarity = np.logical_and(a, b).sum() / union
    return float(1.0 - similarity)


def min_tanimoto_distances(candidates: np.ndarray, references: np.ndarray) -> np.ndarray:
    candidates = np.asarray(candidates, dtype=bool)
    references = np.asarray(references, dtype=bool)
    if references.shape[0] == 0:
        return np.full(candidates.shape[0], np.nan)
    candidate_float = candidates.astype(np.float32, copy=False)
    reference_float = references.astype(np.float32, copy=False)
    intersection = candidate_float @ reference_float.T
    union = (
        candidate_float.sum(axis=1, keepdims=True)
        + reference_float.sum(axis=1, keepdims=True).T
        - intersection
    )
    similarity = np.divide(
        intersection,
        union,
        out=np.ones_like(intersection, dtype=float),
        where=union > 0,
    )
    return np.min(1.0 - similarity, axis=1)


@dataclass(frozen=True)
class TanimotoFrameSpec:
    fingerprint_column: str = "fingerprint"

    def min_distances(self, candidates: pd.DataFrame, references: pd.DataFrame) -> np.ndarray:
        if self.fingerprint_column not in candidates or self.fingerprint_column not in references:
            raise ValueError(f"Missing fingerprint column {self.fingerprint_column!r}.")
        candidate_matrix = np.vstack(candidates[self.fingerprint_column].map(np.asarray))
        if references.empty:
            return np.full(len(candidates), np.nan)
        reference_matrix = np.vstack(references[self.fingerprint_column].map(np.asarray))
        return min_tanimoto_distances(candidate_matrix, reference_matrix)


@dataclass(frozen=True)
class GowerSpec:
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    ranges: dict[str, float]

    @classmethod
    def fit(
        cls,
        development_features: pd.DataFrame,
        numeric_columns: tuple[str, ...],
        categorical_columns: tuple[str, ...],
    ) -> "GowerSpec":
        ranges: dict[str, float] = {}
        for column in numeric_columns:
            values = pd.to_numeric(development_features[column], errors="coerce")
            finite = values[np.isfinite(values)]
            if finite.empty:
                continue
            width = float(finite.max() - finite.min())
            if width > 0:
                ranges[column] = width
        return cls(numeric_columns, categorical_columns, ranges)

    def distance(self, left: pd.Series, right: pd.Series) -> float:
        components: list[float] = []
        for column in self.numeric_columns:
            if column not in self.ranges:
                continue
            a = pd.to_numeric(pd.Series([left.get(column)]), errors="coerce").iloc[0]
            b = pd.to_numeric(pd.Series([right.get(column)]), errors="coerce").iloc[0]
            if not np.isfinite(a) or not np.isfinite(b):
                continue
            components.append(min(1.0, abs(float(a) - float(b)) / self.ranges[column]))
        for column in self.categorical_columns:
            a = left.get(column)
            b = right.get(column)
            if pd.isna(a) or pd.isna(b):
                continue
            components.append(0.0 if str(a) == str(b) else 1.0)
        if not components:
            return float("nan")
        return float(np.mean(components))

    def min_distances(self, candidates: pd.DataFrame, references: pd.DataFrame) -> np.ndarray:
        if references.empty:
            return np.full(len(candidates), np.nan)
        sums = np.zeros((len(candidates), len(references)), dtype=float)
        counts = np.zeros_like(sums, dtype=np.int16)
        for column in self.numeric_columns:
            if column not in self.ranges:
                continue
            left = pd.to_numeric(candidates[column], errors="coerce").to_numpy(dtype=float)
            right = pd.to_numeric(references[column], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(left)[:, None] & np.isfinite(right)[None, :]
            component = np.minimum(
                1.0,
                np.abs(left[:, None] - right[None, :]) / self.ranges[column],
            )
            sums += np.where(valid, component, 0.0)
            counts += valid
        for column in self.categorical_columns:
            left = candidates[column].astype("object").to_numpy()
            right = references[column].astype("object").to_numpy()
            valid = pd.notna(left)[:, None] & pd.notna(right)[None, :]
            component = left[:, None].astype(str) != right[None, :].astype(str)
            sums += np.where(valid, component, 0.0)
            counts += valid
        matrix = np.divide(
            sums,
            counts,
            out=np.full_like(sums, np.nan, dtype=float),
            where=counts > 0,
        )
        finite = np.isfinite(matrix)
        result = np.full(len(candidates), np.nan, dtype=float)
        rows = finite.any(axis=1)
        result[rows] = np.where(finite[rows], matrix[rows], np.inf).min(axis=1)
        return result

