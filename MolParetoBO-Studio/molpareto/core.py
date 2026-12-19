"""Core chemistry and optimization logic extracted from the project notebook.

The functions here preserve the original MolParetoBO endpoint definitions,
mutation operators, Random Forest surrogate, and acquisition strategy while
making them reusable from a web application and tests.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdFingerprintGenerator
from rdkit.Chem import rdMolDescriptors
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

try:
    from rdkit.Contrib.SA_Score import sascorer
except ImportError as exc:  # pragma: no cover - depends on RDKit packaging
    raise ImportError(
        "RDKit's SA_Score contribution is required. Install the 'rdkit' PyPI package."
    ) from exc


SEED_NAME = "Ibuprofen"
SEED_SMILES = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
LOGP_TARGET = 2.5
TARGET_COLUMNS = ["qed", "sa", "logp", "logs", "tox"]
OBJECTIVE_COLUMNS = ["qed", "neg_sa", "logp_fit", "logs", "neg_tox"]
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def molecule_from_smiles(smiles: str) -> Chem.Mol:
    """Parse and sanitize a SMILES string, raising a user-facing error."""

    text = (smiles or "").strip()
    if not text:
        raise ValueError("Enter a SMILES string to continue.")
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        raise ValueError("RDKit could not parse this SMILES string.")
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise ValueError("The molecule could not be sanitized by RDKit.") from exc
    return mol


def canonical_smiles(smiles: str) -> str:
    return Chem.MolToSmiles(molecule_from_smiles(smiles))


def esol_logs(mol: Chem.Mol) -> float:
    """ESOL-style aqueous solubility estimate used in the source notebook."""

    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    rotatable = Lipinski.NumRotatableBonds(mol)
    ring_count = rdMolDescriptors.CalcNumRings(mol) or 1
    aromatic_fraction = Lipinski.NumAromaticRings(mol) / max(1, ring_count)
    return float(
        0.16
        - 0.63 * logp
        - 0.0062 * mw
        + 0.066 * rotatable
        - 0.74 * aromatic_fraction
    )


def toxicity_proxy(mol: Chem.Mol) -> float:
    """Transparent teaching proxy from the notebook; not a tox model."""

    score = 0.0
    for smarts in ["[N+](=O)[O-]", "C(=O)Cl", "[As]", "N=N", "[S;D2][S;D2]", "C#N"]:
        pattern = Chem.MolFromSmarts(smarts)
        if pattern and mol.HasSubstructMatch(pattern):
            score += 0.25
    logp = Crippen.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    if logp > 5:
        score += 0.15 * (logp - 5)
    if mw > 500:
        score += 0.002 * (mw - 500)
    aniline = Chem.MolFromSmarts("c[NH2]")
    if aniline and mol.HasSubstructMatch(aniline):
        score += 0.2
    return float(min(score, 2.0))


def score_molecule(
    mol: Chem.Mol,
    *,
    name: str | None = None,
    smiles: str | None = None,
) -> dict[str, float | str | None]:
    """Evaluate the five MolParetoBO oracle endpoints."""

    logp = Crippen.MolLogP(mol)
    return {
        "name": name,
        "smiles": smiles or Chem.MolToSmiles(mol),
        "qed": float(QED.qed(mol)),
        "sa": float(sascorer.calculateScore(mol)),
        "logp": float(logp),
        "logp_fit": float(-abs(logp - LOGP_TARGET)),
        "logs": esol_logs(mol),
        "tox": toxicity_proxy(mol),
        "mw": float(Descriptors.MolWt(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)),
        "rings": int(rdMolDescriptors.CalcNumRings(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
    }


def score_smiles(smiles: str, *, name: str | None = None) -> dict[str, float | str | None]:
    mol = molecule_from_smiles(smiles)
    return score_molecule(mol, name=name, smiles=Chem.MolToSmiles(mol))


def validate_seed_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a notebook-style seed table and canonicalize its SMILES values."""

    required = {"name", "smiles"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Seed CSV is missing required columns: {', '.join(sorted(missing))}.")
    if frame.empty:
        raise ValueError("Seed CSV must contain at least one molecule.")
    result = frame.loc[:, ["name", "smiles"]].copy()
    result["name"] = result["name"].astype(str).str.strip()
    if result["name"].eq("").any():
        raise ValueError("Every seed molecule requires a non-empty name.")
    canonical: list[str] = []
    for row_number, smiles in enumerate(result["smiles"], start=2):
        try:
            canonical.append(canonical_smiles(str(smiles)))
        except ValueError as exc:
            raise ValueError(f"Invalid SMILES on CSV row {row_number}: {exc}") from exc
    result["smiles"] = canonical
    if result["smiles"].duplicated().any():
        raise ValueError("Seed CSV contains duplicate molecules after SMILES canonicalization.")
    return result.reset_index(drop=True)


def _sanitize_or_none(mol: Chem.Mol | None) -> Chem.Mol | None:
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        return Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    except Exception:
        return None


def add_methyl(mol: Chem.Mol, atom_idx: int) -> Chem.Mol | None:
    rw = Chem.RWMol(Chem.Mol(mol))
    atom = rw.GetAtomWithIdx(atom_idx)
    if atom.GetTotalNumHs() < 1:
        return None
    new_idx = rw.AddAtom(Chem.Atom(6))
    rw.AddBond(atom_idx, new_idx, Chem.BondType.SINGLE)
    return _sanitize_or_none(rw.GetMol())


def remove_methyl(mol: Chem.Mol, methyl_idx: int) -> Chem.Mol | None:
    atom = mol.GetAtomWithIdx(methyl_idx)
    if atom.GetSymbol() != "C" or atom.GetDegree() != 1:
        return None
    if atom.GetNeighbors()[0].GetSymbol() != "C":
        return None
    rw = Chem.RWMol(Chem.Mol(mol))
    rw.RemoveAtom(methyl_idx)
    return _sanitize_or_none(rw.GetMol())


def substitute_aromatic_h(mol: Chem.Mol, atom_idx: int, group: str) -> Chem.Mol | None:
    atom = mol.GetAtomWithIdx(atom_idx)
    if not atom.GetIsAromatic() or atom.GetTotalNumHs() < 1:
        return None
    atomic_numbers = {"F": 9, "Cl": 17, "OH": 8, "Me": 6}
    if group not in atomic_numbers:
        return None
    rw = Chem.RWMol(Chem.Mol(mol))
    new_idx = rw.AddAtom(Chem.Atom(atomic_numbers[group]))
    rw.AddBond(atom_idx, new_idx, Chem.BondType.SINGLE)
    return _sanitize_or_none(rw.GetMol())


def passes_filters(
    mol: Chem.Mol | None,
    *,
    qed_min: float = 0.3,
    mw_min: float = 150,
    mw_max: float = 450,
    heavy_atoms_min: int = 8,
) -> bool:
    if mol is None:
        return False
    mw = Descriptors.MolWt(mol)
    if not mw_min <= mw <= mw_max:
        return False
    if mol.GetNumHeavyAtoms() < heavy_atoms_min:
        return False
    try:
        return bool(QED.qed(mol) >= qed_min)
    except Exception:
        return False


def generate_mutants(
    parent_mol: Chem.Mol,
    *,
    qed_min: float = 0.3,
    mw_min: float = 150,
    mw_max: float = 450,
    operators: Sequence[str] = ("methyl_add", "methyl_remove", "ring_F", "ring_Cl", "ring_OH", "ring_Me"),
) -> list[dict[str, object]]:
    """Generate one interpretable mutation shell around a parent molecule."""

    records: list[dict[str, object]] = []
    seen = {Chem.MolToSmiles(parent_mol)}

    if "methyl_add" in operators:
        for atom in parent_mol.GetAtoms():
            if atom.GetSymbol() != "C" or atom.GetTotalNumHs() < 1:
                continue
            carbonyl_adjacent = any(
                neighbor.GetSymbol() == "O"
                and parent_mol.GetBondBetweenAtoms(atom.GetIdx(), neighbor.GetIdx()).GetBondType()
                == Chem.BondType.DOUBLE
                for neighbor in atom.GetNeighbors()
            )
            if carbonyl_adjacent:
                continue
            mutant = add_methyl(parent_mol, atom.GetIdx())
            _append_mutant(records, seen, mutant, f"methyl_add@{atom.GetIdx()}", qed_min, mw_min, mw_max)

    if "methyl_remove" in operators:
        for atom in parent_mol.GetAtoms():
            if atom.GetSymbol() == "C" and atom.GetDegree() == 1:
                mutant = remove_methyl(parent_mol, atom.GetIdx())
                _append_mutant(records, seen, mutant, f"methyl_remove@{atom.GetIdx()}", qed_min, mw_min, mw_max)

    group_map = {"ring_F": "F", "ring_Cl": "Cl", "ring_OH": "OH", "ring_Me": "Me"}
    enabled_groups = [group for key, group in group_map.items() if key in operators]
    for atom in parent_mol.GetAtoms():
        if not (atom.GetIsAromatic() and atom.GetSymbol() == "C" and atom.GetTotalNumHs() >= 1):
            continue
        for group in enabled_groups:
            mutant = substitute_aromatic_h(parent_mol, atom.GetIdx(), group)
            _append_mutant(records, seen, mutant, f"ring_{group}@{atom.GetIdx()}", qed_min, mw_min, mw_max)

    return records


def _append_mutant(
    records: list[dict[str, object]],
    seen: set[str],
    mutant: Chem.Mol | None,
    mutation: str,
    qed_min: float,
    mw_min: float,
    mw_max: float,
) -> None:
    if mutant is None:
        return
    smiles = Chem.MolToSmiles(mutant)
    if smiles in seen:
        return
    seen.add(smiles)
    records.append(
        {
            "mutation": mutation,
            "smiles": smiles,
            "mol": mutant,
            "kept": passes_filters(
                mutant, qed_min=qed_min, mw_min=mw_min, mw_max=mw_max
            ),
        }
    )


def build_candidate_pool(
    seed_smiles: str = SEED_SMILES,
    *,
    generations: int = 2,
    max_parents: int = 6,
    qed_min: float = 0.3,
    mw_min: float = 150,
    mw_max: float = 450,
    operators: Sequence[str] = ("methyl_add", "methyl_remove", "ring_F", "ring_Cl", "ring_OH", "ring_Me"),
) -> pd.DataFrame:
    """Create and score a deduplicated multi-generation candidate pool."""

    seed_mol = molecule_from_smiles(seed_smiles)
    seed_canonical = Chem.MolToSmiles(seed_mol)
    rows: list[dict[str, object]] = []
    seed_row = score_molecule(seed_mol, name="Seed", smiles=seed_canonical)
    seed_row.update({"mutation": "SEED", "generation": 0, "parent": "—", "kept": True})
    rows.append(seed_row)

    known = {seed_canonical}
    parents: list[tuple[str, Chem.Mol, str]] = [(seed_canonical, seed_mol, "Seed")]

    # Keep an explicit upper bound for interactive use while allowing deeper
    # beam searches than the three-generation notebook demonstration.
    for generation in range(1, max(1, min(int(generations), 20)) + 1):
        generated: list[dict[str, object]] = []
        for parent_smiles, parent_mol, parent_label in parents[:max_parents]:
            for record in generate_mutants(
                parent_mol,
                qed_min=qed_min,
                mw_min=mw_min,
                mw_max=mw_max,
                operators=operators,
            ):
                smiles = str(record["smiles"])
                if smiles in known:
                    continue
                known.add(smiles)
                scored = score_molecule(record["mol"], name=str(record["mutation"]), smiles=smiles)
                scored.update(
                    {
                        "mutation": str(record["mutation"]),
                        "generation": generation,
                        "parent": parent_label,
                        "kept": bool(record["kept"]),
                    }
                )
                rows.append(scored)
                generated.append({**record, **scored})

        if not generated:
            break
        kept = [record for record in generated if record["kept"]]
        kept.sort(key=lambda item: (float(item["qed"]), float(item["logs"])), reverse=True)
        parents = [
            (str(item["smiles"]), item["mol"], f"g{generation}:{item['mutation']}")
            for item in kept[:max_parents]
        ]

    frame = pd.DataFrame(rows).drop_duplicates("smiles").reset_index(drop=True)
    return frame


def objective_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Return an objective matrix where every dimension is maximized."""

    return np.column_stack(
        [
            frame["qed"].to_numpy(float),
            -frame["sa"].to_numpy(float),
            -np.abs(frame["logp"].to_numpy(float) - LOGP_TARGET),
            frame["logs"].to_numpy(float),
            -frame["tox"].to_numpy(float),
        ]
    )


def is_pareto_efficient(objectives: np.ndarray) -> np.ndarray:
    """Return a boolean mask of non-dominated points (maximize all columns)."""

    if len(objectives) == 0:
        return np.zeros(0, dtype=bool)
    keep = np.ones(objectives.shape[0], dtype=bool)
    for index in range(objectives.shape[0]):
        if not keep[index]:
            continue
        dominates = np.all(objectives >= objectives[index], axis=1) & np.any(
            objectives > objectives[index], axis=1
        )
        dominates[index] = False
        if np.any(dominates):
            keep[index] = False
    return keep


def label_pareto(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy().reset_index(drop=True)
    result["on_front"] = is_pareto_efficient(objective_matrix(result))
    return result


def hypervolume_2d(points: np.ndarray, reference: np.ndarray) -> float:
    points = points[np.all(points > reference, axis=1)]
    if len(points) == 0:
        return 0.0
    points = points[np.argsort(-points[:, 0])]
    volume, best_y = 0.0, float(reference[1])
    for x_value, y_value in points:
        if y_value > best_y:
            volume += (x_value - reference[0]) * (y_value - best_y)
            best_y = y_value
    return float(max(volume, 0.0))


def fingerprint(mol: Chem.Mol) -> np.ndarray:
    fp = _MORGAN.GetFingerprint(mol)
    values = np.zeros((2048,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, values)
    return values


def fingerprints(smiles_values: Iterable[str]) -> np.ndarray:
    return np.vstack([fingerprint(molecule_from_smiles(smiles)) for smiles in smiles_values])


def fit_surrogate(labelled: pd.DataFrame, *, random_state: int = 42) -> MultiOutputRegressor:
    model = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=160,
            max_depth=8,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1,
        )
    )
    model.fit(fingerprints(labelled["smiles"]), labelled[TARGET_COLUMNS].to_numpy(float))
    return model


def predict_with_uncertainty(
    model: MultiOutputRegressor, candidate_fingerprints: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    means: list[np.ndarray] = []
    standard_deviations: list[np.ndarray] = []
    for estimator in model.estimators_:
        predictions = np.stack(
            [tree.predict(candidate_fingerprints) for tree in estimator.estimators_], axis=0
        )
        means.append(predictions.mean(axis=0))
        standard_deviations.append(predictions.std(axis=0))
    return np.column_stack(means), np.column_stack(standard_deviations)


def _minmax(values: np.ndarray) -> np.ndarray:
    result = values.astype(float).copy()
    for column in range(result.shape[1]):
        low, high = result[:, column].min(), result[:, column].max()
        result[:, column] = 0.5 if high - low < 1e-12 else (result[:, column] - low) / (high - low)
    return result


def acquisition_scores(
    model: MultiOutputRegressor,
    candidates: pd.DataFrame,
    labelled: pd.DataFrame,
    *,
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
) -> pd.DataFrame:
    """Rank candidates by predicted quality, uncertainty, and diversity."""

    candidate_fp = fingerprints(candidates["smiles"])
    labelled_fp = fingerprints(labelled["smiles"])
    mean, std = predict_with_uncertainty(model, candidate_fp)
    maximize = np.column_stack(
        [mean[:, 0], -mean[:, 1], -np.abs(mean[:, 2] - LOGP_TARGET), mean[:, 3], -mean[:, 4]]
    )
    quality = _minmax(maximize).mean(axis=1)
    uncertainty = std.mean(axis=1)
    if uncertainty.max() > uncertainty.min():
        uncertainty = (uncertainty - uncertainty.min()) / (uncertainty.max() - uncertainty.min())
    else:
        uncertainty = np.zeros_like(uncertainty)

    diversity_values: list[float] = []
    for candidate in candidate_fp:
        similarities = [
            float(np.sum(candidate & known) / max(1, np.sum(candidate | known)))
            for known in labelled_fp
        ]
        diversity_values.append(1.0 - float(np.mean(similarities)))
    diversity = np.asarray(diversity_values)
    if diversity.max() > diversity.min():
        diversity = (diversity - diversity.min()) / (diversity.max() - diversity.min())

    ranked = candidates.copy()
    ranked["pred_qed"] = mean[:, 0]
    ranked["pred_sa"] = mean[:, 1]
    ranked["pred_logp"] = mean[:, 2]
    ranked["pred_logs"] = mean[:, 3]
    ranked["pred_tox"] = mean[:, 4]
    ranked["acq_quality"] = quality
    ranked["acq_uncertainty"] = uncertainty
    ranked["acq_diversity"] = diversity
    ranked["acquisition"] = alpha * quality + beta * uncertainty + gamma * diversity
    return ranked.sort_values("acquisition", ascending=False)


def run_active_loop(
    pool: pd.DataFrame,
    *,
    initial_size: int = 12,
    iterations: int = 4,
    batch_size: int = 4,
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Run the notebook's surrogate-assisted selection loop on a scored pool."""

    eligible = pool[pool["kept"]].drop_duplicates("smiles").reset_index(drop=True)
    if len(eligible) < 4:
        raise ValueError("Too few suitable molecules were generated. Relax the filters or add operators.")

    rng = np.random.default_rng(random_state)
    seed_index = int(eligible.index[eligible["mutation"] == "SEED"][0]) if (eligible["mutation"] == "SEED").any() else 0
    other_indices = [index for index in eligible.index if index != seed_index]
    rng.shuffle(other_indices)
    selected_indices = [seed_index, *other_indices[: max(3, min(initial_size, len(eligible)) - 1)]]
    labelled = eligible.loc[selected_indices].copy().reset_index(drop=True)
    remaining = eligible.drop(index=selected_indices).copy().reset_index(drop=True)

    history_rows: list[dict[str, object]] = []
    selected_batches: list[pd.DataFrame] = []

    def add_history(iteration: int, batch: pd.DataFrame | None = None) -> None:
        front = label_pareto(labelled)
        front_points = np.column_stack([front.loc[front["on_front"], "qed"], -front.loc[front["on_front"], "sa"]])
        history_rows.append(
            {
                "iteration": iteration,
                "labelled": len(labelled),
                "remaining": len(remaining),
                "front_size": int(front["on_front"].sum()),
                "hypervolume": hypervolume_2d(front_points, np.array([0.3, -5.0])),
                "batch": "Initial design" if batch is None else "; ".join(batch["mutation"].astype(str)),
                "mean_acquisition": np.nan if batch is None else float(batch["acquisition"].mean()),
            }
        )

    add_history(0)
    for iteration in range(1, max(0, int(iterations)) + 1):
        if remaining.empty:
            break
        model = fit_surrogate(labelled, random_state=random_state + iteration)
        ranked = acquisition_scores(
            model,
            remaining,
            labelled,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
        batch = ranked.head(min(batch_size, len(ranked))).copy()
        batch["selected_iteration"] = iteration
        selected_batches.append(batch)
        labelled = pd.concat([labelled, batch[eligible.columns]], ignore_index=True)
        remaining = remaining[~remaining["smiles"].isin(batch["smiles"])].reset_index(drop=True)
        add_history(iteration, batch)

    labelled = label_pareto(labelled)
    labelled["status"] = np.where(labelled["on_front"], "Pareto front", "Evaluated")
    if selected_batches:
        selections = pd.concat(selected_batches, ignore_index=True)
    else:
        selections = pd.DataFrame()
    return {
        "labelled": labelled,
        "remaining": remaining,
        "history": pd.DataFrame(history_rows),
        "selections": selections,
        "pool": eligible,
    }


def evaluate_surrogate(
    pool: pd.DataFrame,
    *,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, object]:
    """Reproduce the notebook holdout check for the five-output RF surrogate."""

    eligible = pool.loc[pool["kept"].astype(bool)].drop_duplicates("smiles").reset_index(drop=True)
    if len(eligible) < 8:
        raise ValueError("At least eight suitable molecules are required for surrogate validation.")
    indices = np.arange(len(eligible))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=float(test_size),
        random_state=int(random_state),
    )
    train = eligible.iloc[train_indices].reset_index(drop=True)
    test = eligible.iloc[test_indices].reset_index(drop=True)
    model = fit_surrogate(train, random_state=random_state)
    predicted = model.predict(fingerprints(test["smiles"]))
    observed = test[TARGET_COLUMNS].to_numpy(float)
    metrics: list[dict[str, float | str]] = []
    for column, endpoint in enumerate(TARGET_COLUMNS):
        metrics.append(
            {
                "endpoint": endpoint,
                "mae": float(mean_absolute_error(observed[:, column], predicted[:, column])),
                "r2": (
                    float(r2_score(observed[:, column], predicted[:, column]))
                    if len(test) >= 2
                    else float("nan")
                ),
            }
        )
    predictions = test[["name", "mutation", "smiles"]].copy()
    for column, endpoint in enumerate(TARGET_COLUMNS):
        predictions[f"observed_{endpoint}"] = observed[:, column]
        predictions[f"predicted_{endpoint}"] = predicted[:, column]
    return {
        "model": model,
        "metrics": pd.DataFrame(metrics),
        "predictions": predictions,
        "train": train,
        "test": test,
    }


def run_notebook_workflow(
    seed_smiles: str = SEED_SMILES,
    *,
    generations: int = 2,
    max_parents: int = 6,
    qed_min: float = 0.3,
    mw_min: float = 150,
    mw_max: float = 450,
    operators: Sequence[str] = (
        "methyl_add",
        "methyl_remove",
        "ring_F",
        "ring_Cl",
        "ring_OH",
        "ring_Me",
    ),
    initial_size: int = 12,
    iterations: int = 4,
    batch_size: int = 4,
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
    random_state: int = 42,
) -> dict[str, object]:
    """Run the notebook's core pipeline without its presentation-only cells."""

    pool = build_candidate_pool(
        seed_smiles,
        generations=generations,
        max_parents=max_parents,
        qed_min=qed_min,
        mw_min=mw_min,
        mw_max=mw_max,
        operators=operators,
    )
    labelled_pool = label_pareto(pool.loc[pool["kept"].astype(bool)].reset_index(drop=True))
    loop = run_active_loop(
        pool,
        initial_size=initial_size,
        iterations=iterations,
        batch_size=batch_size,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        random_state=random_state,
    )
    return {
        "seed": pd.DataFrame([score_smiles(seed_smiles, name="Seed")]),
        "generated_pool": pool,
        "pareto": labelled_pool,
        "surrogate": evaluate_surrogate(pool, random_state=random_state),
        **loop,
    }
