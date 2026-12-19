from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .schemas import GenericSchema


def pki_from_ki_nm(value: float) -> float:
    """Convert a finite positive Ki in nM to pKi = 9 - log10(Ki)."""
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError("Ki must be finite and strictly positive.")
    return 9.0 - math.log10(numeric)


def validate_generic_frame(frame: pd.DataFrame, schema: GenericSchema) -> list[str]:
    errors: list[str] = []
    required = {schema.id_column, schema.endpoint_column, *schema.feature_columns}
    missing = sorted(required.difference(frame.columns))
    if missing:
        errors.append(f"Missing columns: {', '.join(missing)}")
        return errors
    ids = frame[schema.id_column]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
        errors.append("Object IDs must be present and non-empty.")
    duplicated = ids.astype(str).duplicated(keep=False)
    if duplicated.any():
        values = sorted(ids.astype(str)[duplicated].unique())[:10]
        errors.append(f"Object IDs must be unique; duplicates include: {', '.join(values)}")
    endpoint = pd.to_numeric(frame[schema.endpoint_column], errors="coerce")
    present = frame[schema.endpoint_column].notna()
    invalid_endpoint = present & ~np.isfinite(endpoint)
    if invalid_endpoint.any():
        errors.append(f"{int(invalid_endpoint.sum())} endpoint values are not finite numbers.")
    for column in schema.numeric_features:
        converted = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].notna() & ~np.isfinite(converted)
        if invalid.any():
            errors.append(f"Numeric feature {column!r} contains {int(invalid.sum())} invalid values.")
    return errors


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


@dataclass
class FittedFeatureEncoder:
    schema: GenericSchema
    transformer: ColumnTransformer

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.transformer.transform(frame.loc[:, self.schema.feature_columns])
        return np.asarray(matrix, dtype=float)


def fit_feature_encoder(frame: pd.DataFrame, schema: GenericSchema) -> FittedFeatureEncoder:
    """Fit imputation and one-hot encoding using labelled data only."""
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if schema.numeric_features:
        numeric = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ]
        )
        transformers.append(("numeric", numeric, list(schema.numeric_features)))
    if schema.categorical_features:
        categorical = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", _one_hot_encoder()),
            ]
        )
        transformers.append(("categorical", categorical, list(schema.categorical_features)))
    transformer = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)
    transformer.fit(frame.loc[:, schema.feature_columns])
    return FittedFeatureEncoder(schema=schema, transformer=transformer)


MOLECULE_DESCRIPTOR_COLUMNS = ("MW", "cLogP", "TPSA", "HBD", "HBA", "RotBonds")


def molecule_features_from_smiles(smiles_values: Iterable[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the six manuscript descriptors and 2048-bit Morgan fingerprints."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows: list[dict[str, float | str]] = []
    fingerprints: list[np.ndarray] = []
    for raw in smiles_values:
        molecule = Chem.MolFromSmiles(str(raw))
        if molecule is None:
            raise ValueError(f"Invalid SMILES: {raw!r}")
        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        rows.append(
            {
                "canonical_smiles": canonical,
                "MW": float(Descriptors.MolWt(molecule)),
                "cLogP": float(Crippen.MolLogP(molecule)),
                "TPSA": float(rdMolDescriptors.CalcTPSA(molecule)),
                "HBD": float(Lipinski.NumHDonors(molecule)),
                "HBA": float(Lipinski.NumHAcceptors(molecule)),
                "RotBonds": float(Lipinski.NumRotatableBonds(molecule)),
            }
        )
        fp = generator.GetFingerprint(molecule)
        array = np.zeros((2048,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, array)
        fingerprints.append(array)
    return pd.DataFrame(rows), np.vstack(fingerprints) if fingerprints else np.empty((0, 2048), dtype=np.uint8)

