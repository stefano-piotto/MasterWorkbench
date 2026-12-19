from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from .acquisition import greedy_acquisition, random_acquisition
from .distance import GowerSpec, TanimotoFrameSpec
from .models import fit_forest_ensemble
from .schemas import DEFAULT_POLICIES, EnsembleConfig, GenericSchema, Objective


@dataclass(frozen=True)
class BenchmarkResult:
    curves: pd.DataFrame
    acquisitions: pd.DataFrame
    split: pd.DataFrame


@dataclass(frozen=True)
class RepeatedBenchmarkResult:
    curves: pd.DataFrame
    acquisitions: pd.DataFrame
    splits: pd.DataFrame
    paired_summary: pd.DataFrame
    manifest: dict


def normalized_aulc(observed: np.ndarray, mae: np.ndarray) -> float:
    x = np.asarray(observed, dtype=float)
    y = np.asarray(mae, dtype=float)
    if len(x) < 2 or len(x) != len(y):
        raise ValueError("AULC requires at least two aligned observations.")
    width = float(x[-1] - x[0])
    if width <= 0:
        raise ValueError("Observed budgets must be strictly increasing.")
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:  # NumPy < 2.0
        trapezoid = np.trapz
    return float(trapezoid(y, x) / width)


def grouped_split(
    frame: pd.DataFrame,
    schema: GenericSchema,
    seed: int,
    test_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    groups = (
        frame[schema.group_column].astype(str).to_numpy()
        if schema.group_column
        else frame[schema.id_column].astype(str).to_numpy()
    )
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    development, test = next(splitter.split(frame, groups=groups))
    if set(groups[development]).intersection(groups[test]):
        raise RuntimeError("Grouped split leaked a group between development and test.")
    return np.asarray(development), np.asarray(test)


def _metrics(y_true: np.ndarray, prediction: np.ndarray) -> tuple[float, float, float]:
    mae = float(mean_absolute_error(y_true, prediction))
    rmse = float(np.sqrt(mean_squared_error(y_true, prediction)))
    r2 = float(r2_score(y_true, prediction)) if len(y_true) >= 2 else float("nan")
    return mae, rmse, r2


def run_quick_benchmark(
    frame: pd.DataFrame,
    schema: GenericSchema,
    seed: int = 42,
    initial_size: int = 20,
    max_new_labels: int = 15,
    batch_size: int = 5,
    policies: tuple[str, ...] = ("Random", "Uncertainty", "Diversity", "Exploitation", "Combined"),
    ensemble_config: EnsembleConfig | None = None,
    distance_kind: str = "gower",
    fingerprint_column: str = "fingerprint",
) -> BenchmarkResult:
    """One-seed retrospective comparison, explicitly intended as a preview."""
    endpoint = pd.to_numeric(frame[schema.endpoint_column], errors="coerce")
    valid_frame = frame.loc[np.isfinite(endpoint)].copy().reset_index(drop=True)
    valid_frame[schema.endpoint_column] = pd.to_numeric(valid_frame[schema.endpoint_column])
    if len(valid_frame) < initial_size + batch_size + 5:
        raise ValueError("Too few fully labelled rows for the requested preview benchmark.")
    development_idx, test_idx = grouped_split(valid_frame, schema, seed)
    development = valid_frame.iloc[development_idx].copy().reset_index(drop=True)
    test = valid_frame.iloc[test_idx].copy().reset_index(drop=True)
    if len(development) < initial_size + batch_size:
        raise ValueError("Grouped split left too few development objects for the budget.")
    rng = np.random.default_rng(seed)
    stable_order = np.arange(len(development))
    rng.shuffle(stable_order)
    initial_indices = list(stable_order[:initial_size])
    pool_indices = list(stable_order[initial_size:])
    common_new_budget = min(max_new_labels, len(pool_indices))
    common_new_budget -= common_new_budget % batch_size
    if common_new_budget < batch_size:
        raise ValueError("The common acquisition budget is smaller than one batch.")
    if distance_kind == "gower":
        diversity_columns = schema.feature_columns
        distance_spec = GowerSpec.fit(
            development.loc[:, diversity_columns],
            schema.numeric_features,
            schema.categorical_features,
        )
    elif distance_kind == "tanimoto":
        if fingerprint_column not in development:
            raise ValueError(f"Molecular benchmark requires {fingerprint_column!r}.")
        diversity_columns = (fingerprint_column,)
        distance_spec = TanimotoFrameSpec(fingerprint_column)
    else:
        raise ValueError("distance_kind must be 'gower' or 'tanimoto'.")
    target_values = development[schema.endpoint_column].to_numpy(dtype=float)
    if schema.objective == Objective.MAXIMIZE:
        threshold = float(np.quantile(target_values, 0.9))
        top_ids = set(development.loc[target_values >= threshold, schema.id_column].astype(str))
    else:
        threshold = float(np.quantile(target_values, 0.1))
        top_ids = set(development.loc[target_values <= threshold, schema.id_column].astype(str))
    curves: list[dict[str, float | int | str]] = []
    acquisitions: list[dict[str, float | int | str]] = []
    config = ensemble_config or EnsembleConfig(seed=seed)

    for policy_index, policy_name in enumerate(policies):
        if policy_name not in DEFAULT_POLICIES:
            raise ValueError(f"Unknown policy: {policy_name}")
        labelled_indices = list(initial_indices)
        remaining_indices = list(pool_indices)
        iteration = 0
        while True:
            labelled = development.iloc[labelled_indices].copy().reset_index(drop=True)
            ensemble = fit_forest_ensemble(labelled, schema, config)
            test_prediction, test_uncertainty = ensemble.predict(test)
            mae, rmse, r2 = _metrics(test[schema.endpoint_column].to_numpy(dtype=float), test_prediction)
            labelled_targets = labelled[schema.endpoint_column].to_numpy(dtype=float)
            best = float(labelled_targets.max() if schema.objective == Objective.MAXIMIZE else labelled_targets.min())
            measured_ids = set(labelled[schema.id_column].astype(str))
            curves.append(
                {
                    "seed": seed,
                    "policy": policy_name,
                    "iteration": iteration,
                    "n_observed": len(labelled_indices),
                    "mae": mae,
                    "rmse": rmse,
                    "r2": r2,
                    "best_observed": best,
                    "top_decile_recovery": len(top_ids.intersection(measured_ids)) / max(1, len(top_ids)),
                    "mean_test_uncertainty": float(np.mean(test_uncertainty)),
                }
            )
            acquired_so_far = len(labelled_indices) - initial_size
            if acquired_so_far >= common_new_budget:
                break
            pool = development.iloc[remaining_indices].copy().reset_index(drop=True)
            if policy_name == "Random":
                selected = random_acquisition(
                    pool[schema.id_column],
                    batch_size,
                    seed=seed * 1000 + policy_index * 100 + iteration,
                    iteration=iteration + 1,
                )
            else:
                mean, uncertainty = ensemble.predict(pool)
                selected = greedy_acquisition(
                    pool[schema.id_column],
                    pool.loc[:, diversity_columns],
                    labelled.loc[:, diversity_columns],
                    mean,
                    uncertainty,
                    distance_spec,
                    DEFAULT_POLICIES[policy_name],
                    batch_size=batch_size,
                    objective=schema.objective,
                    iteration=iteration + 1,
                )
            if selected.empty:
                break
            id_to_index = {
                str(development.iloc[index][schema.id_column]): index for index in remaining_indices
            }
            chosen_indices = [id_to_index[str(object_id)] for object_id in selected["object_id"]]
            for row in selected.to_dict("records"):
                row.update({"seed": seed, "policy": policy_name})
                acquisitions.append(row)
            labelled_indices.extend(chosen_indices)
            chosen_set = set(chosen_indices)
            remaining_indices = [index for index in remaining_indices if index not in chosen_set]
            iteration += 1

    curves_frame = pd.DataFrame(curves)
    curves_frame["aulc"] = np.nan
    for policy_name, group in curves_frame.groupby("policy"):
        value = normalized_aulc(group["n_observed"].to_numpy(), group["mae"].to_numpy())
        curves_frame.loc[group.index, "aulc"] = value
    split_frame = pd.DataFrame(
        {
            "object_id": valid_frame[schema.id_column].astype(str),
            "split": np.where(valid_frame.index.isin(test_idx), "test_H", "development"),
            "seed": seed,
        }
    )
    return BenchmarkResult(curves_frame, pd.DataFrame(acquisitions), split_frame)


def _dataset_hash(frame: pd.DataFrame, schema: GenericSchema, fingerprint_column: str) -> str:
    columns = [schema.id_column, schema.endpoint_column, *schema.feature_columns]
    if schema.group_column:
        columns.append(schema.group_column)
    stable = frame.loc[:, list(dict.fromkeys(columns))].copy()
    if fingerprint_column in frame:
        stable[fingerprint_column] = frame[fingerprint_column].map(
            lambda value: np.asarray(value, dtype=np.uint8).tobytes().hex()
        )
    payload = stable.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def paired_aulc_summary(
    curves: pd.DataFrame,
    *,
    bootstrap_seed: int = 2027,
    bootstrap_samples: int = 5000,
    mae_threshold: float | None = None,
) -> pd.DataFrame:
    required = {"seed", "policy", "n_observed", "mae"}
    if not required.issubset(curves.columns):
        raise ValueError(f"Curves are missing: {', '.join(sorted(required.difference(curves.columns)))}")
    budgets = curves.groupby(["seed", "policy"])["n_observed"].agg(["min", "max", "count"])
    reference = budgets.groupby(level=0).first()
    aligned = budgets.join(reference, rsuffix="_reference")
    if not (
        (aligned["min"] == aligned["min_reference"])
        & (aligned["max"] == aligned["max_reference"])
        & (aligned["count"] == aligned["count_reference"])
    ).all():
        raise ValueError("Paired AULC requires equal observed budgets for every policy within each seed.")
    aulc_rows: list[dict[str, object]] = []
    attainment_rows: list[dict[str, object]] = []
    for (seed, policy), group in curves.groupby(["seed", "policy"]):
        ordered = group.sort_values("n_observed")
        aulc_rows.append(
            {
                "seed": int(seed),
                "policy": policy,
                "aulc": normalized_aulc(ordered["n_observed"].to_numpy(), ordered["mae"].to_numpy()),
            }
        )
        reached = ordered.loc[ordered["mae"] <= mae_threshold] if mae_threshold is not None else ordered.iloc[0:0]
        attainment_rows.append(
            {
                "seed": int(seed),
                "policy": policy,
                "reached": not reached.empty if mae_threshold is not None else False,
                "n_threshold": int(reached["n_observed"].iloc[0]) if not reached.empty else np.nan,
            }
        )
    aulc = pd.DataFrame(aulc_rows)
    attainment = pd.DataFrame(attainment_rows)
    random_values = aulc.loc[aulc["policy"] == "Random", ["seed", "aulc"]].rename(
        columns={"aulc": "random_aulc"}
    )
    if random_values["seed"].duplicated().any() or random_values.empty:
        raise ValueError("Exactly one Random result is required for every seed.")
    paired = aulc.merge(random_values, on="seed", how="left", validate="many_to_one")
    paired["delta_vs_random"] = paired["aulc"] - paired["random_aulc"]
    paired["relative_improvement_pct"] = np.where(
        paired["random_aulc"] != 0,
        100.0 * (paired["random_aulc"] - paired["aulc"]) / paired["random_aulc"],
        np.nan,
    )
    rng = np.random.default_rng(bootstrap_seed)
    result: list[dict[str, object]] = []
    random_attainment = attainment.loc[
        attainment["policy"] == "Random", ["seed", "reached", "n_threshold"]
    ].rename(columns={"reached": "random_reached", "n_threshold": "random_n"})
    for policy, group in paired.groupby("policy", sort=False):
        group = group.sort_values("seed").reset_index(drop=True)
        indices = rng.integers(0, len(group), size=(bootstrap_samples, len(group)))
        sampled_delta = group["delta_vs_random"].to_numpy()[indices].mean(axis=1)
        sampled_relative = np.nanmean(group["relative_improvement_pct"].to_numpy()[indices], axis=1)
        policy_attainment = attainment.loc[attainment["policy"] == policy].merge(
            random_attainment, on="seed", how="left", validate="one_to_one"
        )
        jointly_reached = policy_attainment["reached"] & policy_attainment["random_reached"]
        savings = np.where(
            jointly_reached,
            100.0 * (1.0 - policy_attainment["n_threshold"] / policy_attainment["random_n"]),
            np.nan,
        )
        result.append(
            {
                "policy": policy,
                "n_seeds": len(group),
                "mean_aulc": float(group["aulc"].mean()),
                "mean_delta_vs_random": float(group["delta_vs_random"].mean()),
                "delta_ci_low": float(np.quantile(sampled_delta, 0.025)),
                "delta_ci_high": float(np.quantile(sampled_delta, 0.975)),
                "mean_relative_improvement_pct": float(group["relative_improvement_pct"].mean()),
                "relative_ci_low": float(np.nanquantile(sampled_relative, 0.025)),
                "relative_ci_high": float(np.nanquantile(sampled_relative, 0.975)),
                "attainment_fraction": (
                    float(policy_attainment["reached"].mean()) if mae_threshold is not None else np.nan
                ),
                "paired_attainment_count": int(jointly_reached.sum()) if mae_threshold is not None else 0,
                "mean_experiment_saving_pct": (
                    float(np.nanmean(savings)) if mae_threshold is not None and jointly_reached.any() else np.nan
                ),
            }
        )
    return pd.DataFrame(result)


def run_repeated_benchmark(
    frame: pd.DataFrame,
    schema: GenericSchema,
    *,
    seeds: tuple[int, ...] = tuple(range(20)),
    initial_size: int = 20,
    max_new_labels: int = 150,
    batch_size: int = 5,
    policies: tuple[str, ...] = tuple(DEFAULT_POLICIES),
    ensemble_config: EnsembleConfig | None = None,
    distance_kind: str = "gower",
    fingerprint_column: str = "fingerprint",
    bootstrap_seed: int = 2027,
    bootstrap_samples: int = 5000,
    mae_threshold: float | None = None,
    threshold_provenance: str | None = None,
) -> RepeatedBenchmarkResult:
    if len(set(seeds)) != len(seeds):
        raise ValueError("Benchmark seeds must be unique.")
    results: list[BenchmarkResult] = []
    substitutions: list[dict[str, int]] = []
    for requested_seed in seeds:
        actual_seed = int(requested_seed)
        for replacement in range(101):
            try:
                base = ensemble_config or EnsembleConfig(seed=actual_seed)
                config = EnsembleConfig(
                    n_models=base.n_models,
                    trees_per_model=base.trees_per_model,
                    min_samples_leaf=base.min_samples_leaf,
                    max_features=base.max_features,
                    n_jobs=base.n_jobs,
                    seed=actual_seed,
                )
                result = run_quick_benchmark(
                    frame,
                    schema,
                    seed=actual_seed,
                    initial_size=initial_size,
                    max_new_labels=max_new_labels,
                    batch_size=batch_size,
                    policies=policies,
                    ensemble_config=config,
                    distance_kind=distance_kind,
                    fingerprint_column=fingerprint_column,
                )
                break
            except ValueError:
                if replacement == 100:
                    raise
                actual_seed = int(requested_seed) + 100_000 + replacement
        if actual_seed != requested_seed:
            substitutions.append({"requested_seed": int(requested_seed), "actual_seed": actual_seed})
        result.curves["requested_seed"] = int(requested_seed)
        result.acquisitions["requested_seed"] = int(requested_seed)
        result.split["requested_seed"] = int(requested_seed)
        results.append(result)
    global_max = min(int(result.curves["n_observed"].max()) for result in results)
    curves = pd.concat(
        [result.curves.loc[result.curves["n_observed"] <= global_max] for result in results],
        ignore_index=True,
    )
    acquisitions = pd.concat(results_item.acquisitions for results_item in results).reset_index(drop=True)
    max_iteration = (global_max - initial_size) // batch_size
    if not acquisitions.empty:
        acquisitions = acquisitions.loc[acquisitions["iteration"] <= max_iteration].reset_index(drop=True)
    splits = pd.concat(result.split for result in results).reset_index(drop=True)
    curves["dataset_hash"] = _dataset_hash(frame, schema, fingerprint_column)
    curves["recorded_at"] = datetime.now(timezone.utc).isoformat()
    summary = paired_aulc_summary(
        curves,
        bootstrap_seed=bootstrap_seed,
        bootstrap_samples=bootstrap_samples,
        mae_threshold=mae_threshold,
    )
    manifest = {
        "kind": "ActiveLearn-ED repeated retrospective benchmark",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_hash": curves["dataset_hash"].iloc[0],
        "requested_seeds": list(seeds),
        "seed_substitutions": substitutions,
        "policies": list(policies),
        "initial_size": initial_size,
        "new_label_budget": global_max - initial_size,
        "batch_size": batch_size,
        "distance_kind": distance_kind,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_samples": bootstrap_samples,
        "mae_threshold": mae_threshold,
        "threshold_provenance": threshold_provenance or "not supplied; experiment saving not evaluable",
    }
    return RepeatedBenchmarkResult(curves, acquisitions, splits, summary, manifest)

