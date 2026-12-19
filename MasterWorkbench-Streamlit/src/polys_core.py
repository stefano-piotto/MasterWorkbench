"""Reusable Polys contact-network and symbolic-state analysis.

The implementation follows the extended project notebook while removing the
hard-coded 126 x 13 system assumptions from the numerical core.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SYMBOLS = (
    "L_L",
    "L_M",
    "L_H",
    "M_L",
    "M_M",
    "M_H",
    "H_L",
    "H_M",
    "H_H",
)
SYMBOL_COLORS = {
    "L_L": "#dbeafe",
    "L_M": "#93c5fd",
    "L_H": "#2563eb",
    "M_L": "#dcfce7",
    "M_M": "#86efac",
    "M_H": "#16a34a",
    "H_L": "#ffedd5",
    "H_M": "#fdba74",
    "H_H": "#ea580c",
}
REQUIRED_DISTANCE_COLUMNS = {"frame", "site_i", "site_j", "distance_nm"}


def _finite_numeric(series: pd.Series, name: str) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if not np.isfinite(values.to_numpy(float)).all():
        raise ValueError(f"Column '{name}' must contain only finite numeric values.")
    return values


def validate_distance_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a complete long-form site-pair distance table."""

    missing = REQUIRED_DISTANCE_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(
            "Distance CSV is missing required columns: "
            + ", ".join(sorted(missing))
            + "."
        )
    if frame.empty:
        raise ValueError("Distance table is empty.")

    columns = ["frame", "site_i", "site_j", "distance_nm"]
    if "time_ps" in frame.columns:
        columns.insert(1, "time_ps")
    result = frame.loc[:, columns].copy()
    result["frame"] = _finite_numeric(result["frame"], "frame")
    if np.allclose(result["frame"], np.round(result["frame"])):
        result["frame"] = np.round(result["frame"]).astype(int)
    if "time_ps" not in result.columns:
        result["time_ps"] = result["frame"].astype(float)
    else:
        result["time_ps"] = _finite_numeric(result["time_ps"], "time_ps")
    result["distance_nm"] = _finite_numeric(result["distance_nm"], "distance_nm")
    if (result["distance_nm"] < 0).any():
        raise ValueError("Distances must be greater than or equal to zero.")

    for column in ("site_i", "site_j"):
        result[column] = result[column].astype(str).str.strip()
        if result[column].eq("").any():
            raise ValueError(f"Column '{column}' contains an empty site identifier.")
    if result["site_i"].eq(result["site_j"]).any():
        raise ValueError("Self-pairs are not allowed in the distance table.")

    left = result["site_i"].to_numpy(str)
    right = result["site_j"].to_numpy(str)
    result["site_i"] = np.where(left <= right, left, right)
    result["site_j"] = np.where(left <= right, right, left)
    if result.duplicated(["frame", "site_i", "site_j"]).any():
        raise ValueError("Every unordered site pair may occur only once per frame.")

    if result.groupby("frame")["time_ps"].nunique().gt(1).any():
        raise ValueError("Every frame must have one unique time_ps value.")

    frames = sorted(result["frame"].unique())
    if len(frames) < 2:
        raise ValueError("At least two frames are required for dynamic analysis.")
    sites = sorted(set(result["site_i"]).union(result["site_j"]))
    if len(sites) < 2:
        raise ValueError("At least two distinct sites are required.")
    expected_pairs = set(combinations(sites, 2))
    for frame_value, group in result.groupby("frame", sort=False):
        observed = set(zip(group["site_i"], group["site_j"]))
        if observed != expected_pairs:
            missing_count = len(expected_pairs.difference(observed))
            extra_count = len(observed.difference(expected_pairs))
            raise ValueError(
                f"Frame {frame_value} does not contain the complete site-pair set "
                f"({missing_count} missing, {extra_count} unexpected)."
            )

    return result.sort_values(["frame", "site_i", "site_j"]).reset_index(drop=True)


def generate_synthetic_distances(
    *, n_frames: int = 120, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the six-site synthetic demonstration in the source notebook."""

    if int(n_frames) < 12:
        raise ValueError("Synthetic example requires at least 12 frames.")
    rng = np.random.default_rng(int(random_state))
    sites = pd.DataFrame(
        {
            "site_id": ["S0", "S1", "S2", "S3", "S4", "S5"],
            "site_class": ["polymer", "polymer", "ligand", "water", "lipid", "ion"],
            "region": [
                "backbone",
                "backbone",
                "binding_region",
                "solvent",
                "headgroup",
                "solvent",
            ],
        }
    )
    records: list[dict[str, Any]] = []
    for frame_index in range(int(n_frames)):
        for i, j in combinations(range(len(sites)), 2):
            if (i, j) == (0, 2):
                distance = rng.normal(0.42 if frame_index < 75 else 0.85, 0.07)
            elif (i, j) == (1, 4):
                distance = rng.normal(0.48 if frame_index % 30 < 20 else 0.95, 0.08)
            elif (i, j) == (2, 3):
                distance = rng.normal(0.38 if frame_index % 12 < 5 else 0.9, 0.10)
            else:
                distance = rng.normal(1.0, 0.18)
            records.append(
                {
                    "frame": frame_index,
                    "time_ps": frame_index * 0.1,
                    "site_i": f"S{i}",
                    "site_j": f"S{j}",
                    "distance_nm": max(0.1, float(distance)),
                }
            )
    return validate_distance_table(pd.DataFrame(records)), sites


def contact_matrices_from_distances(
    distance_table: pd.DataFrame, *, cutoff_nm: float
) -> dict[str, Any]:
    """Convert a complete distance table into symmetric contact matrices."""

    table = validate_distance_table(distance_table)
    cutoff = float(cutoff_nm)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Contact cutoff must be a positive finite value in nm.")
    sites = sorted(set(table["site_i"]).union(table["site_j"]))
    frames = np.asarray(sorted(table["frame"].unique()))
    site_index = {site: index for index, site in enumerate(sites)}
    frame_index = {frame: index for index, frame in enumerate(frames)}
    matrices = np.zeros((len(frames), len(sites), len(sites)), dtype=bool)
    for row in table.itertuples(index=False):
        if float(row.distance_nm) <= cutoff:
            t = frame_index[row.frame]
            i = site_index[str(row.site_i)]
            j = site_index[str(row.site_j)]
            matrices[t, i, j] = True
            matrices[t, j, i] = True
    times = (
        table.groupby("frame", sort=True)["time_ps"]
        .first()
        .reindex(frames)
        .to_numpy(float)
    )
    return {
        "matrices": matrices,
        "sites": sites,
        "frames": frames,
        "times_ps": times,
        "cutoff_nm": cutoff,
    }


def contact_evolution(
    distance_table: pd.DataFrame, cutoffs_nm: Sequence[float]
) -> pd.DataFrame:
    table = validate_distance_table(distance_table)
    cutoffs = sorted({float(value) for value in cutoffs_nm})
    if not cutoffs or not np.isfinite(cutoffs).all() or min(cutoffs) <= 0:
        raise ValueError("Provide at least one positive finite contact cutoff.")
    rows: list[dict[str, Any]] = []
    for frame_value, group in table.groupby("frame", sort=True):
        row: dict[str, Any] = {
            "frame": frame_value,
            "time_ps": float(group["time_ps"].iloc[0]),
        }
        distances = group["distance_nm"].to_numpy(float)
        for cutoff in cutoffs:
            row[f"contacts_{cutoff:g}nm"] = int(np.sum(distances <= cutoff))
        rows.append(row)
    return pd.DataFrame(rows)


def pair_persistence(contact_data: dict[str, Any]) -> pd.DataFrame:
    matrices = np.asarray(contact_data["matrices"], dtype=bool)
    sites = list(contact_data["sites"])
    upper_i, upper_j = np.triu_indices(len(sites), k=1)
    persistence = matrices[:, upper_i, upper_j].mean(axis=0)
    return pd.DataFrame(
        {
            "site_i": [sites[index] for index in upper_i],
            "site_j": [sites[index] for index in upper_j],
            "persistence": persistence,
        }
    ).sort_values("persistence", ascending=False, ignore_index=True)


def network_layout(
    persistence: pd.DataFrame,
    *,
    threshold: float,
    all_sites: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    threshold_value = float(threshold)
    if not 0 <= threshold_value <= 1:
        raise ValueError("Persistence threshold must be between 0 and 1.")
    sites = sorted(
        set(all_sites or ())
        .union(persistence.get("site_i", pd.Series(dtype=str)).astype(str))
        .union(persistence.get("site_j", pd.Series(dtype=str)).astype(str))
    )
    angles = np.linspace(0, 2 * np.pi, max(1, len(sites)), endpoint=False)
    nodes = pd.DataFrame(
        {
            "site_id": sites,
            "x": np.cos(angles[: len(sites)]),
            "y": np.sin(angles[: len(sites)]),
        }
    )
    positions = nodes.set_index("site_id")[["x", "y"]].to_dict("index")
    edges = persistence.loc[persistence["persistence"] >= threshold_value].copy()
    if edges.empty:
        for column in ("x", "y", "x2", "y2"):
            edges[column] = pd.Series(dtype=float)
    else:
        edges["x"] = edges["site_i"].map(lambda site: positions[str(site)]["x"])
        edges["y"] = edges["site_i"].map(lambda site: positions[str(site)]["y"])
        edges["x2"] = edges["site_j"].map(lambda site: positions[str(site)]["x"])
        edges["y2"] = edges["site_j"].map(lambda site: positions[str(site)]["y"])
    degree = pd.concat(
        [
            edges[["site_i", "persistence"]].rename(columns={"site_i": "site_id"}),
            edges[["site_j", "persistence"]].rename(columns={"site_j": "site_id"}),
        ],
        ignore_index=True,
    )
    if degree.empty:
        nodes["persistent_degree"] = 0
        nodes["weighted_degree"] = 0.0
    else:
        degree_summary = degree.groupby("site_id")["persistence"].agg(
            persistent_degree="size", weighted_degree="sum"
        )
        nodes = nodes.join(degree_summary, on="site_id").fillna(
            {"persistent_degree": 0, "weighted_degree": 0.0}
        )
        nodes["persistent_degree"] = nodes["persistent_degree"].astype(int)
    return nodes, edges.reset_index(drop=True)


def turnover_series(contact_data: dict[str, Any]) -> pd.DataFrame:
    matrices = np.asarray(contact_data["matrices"], dtype=bool)
    frames = np.asarray(contact_data["frames"])
    times = np.asarray(contact_data["times_ps"], dtype=float)
    upper = np.triu_indices(matrices.shape[1], k=1)
    pair_contacts = matrices[:, upper[0], upper[1]]
    rows: list[dict[str, Any]] = []
    for index in range(1, len(pair_contacts)):
        previous = pair_contacts[index - 1]
        current = pair_contacts[index]
        intersection = int(np.sum(previous & current))
        union = int(np.sum(previous | current))
        rows.append(
            {
                "frame": frames[index],
                "time_ps": float(times[index]),
                "jaccard": intersection / union if union else np.nan,
                "formed": int(np.sum(~previous & current)),
                "broken": int(np.sum(previous & ~current)),
                "persistent": intersection,
                "contacts_previous": int(previous.sum()),
                "contacts_current": int(current.sum()),
            }
        )
    return pd.DataFrame(rows)


def lag_sensitivity(
    contact_data: dict[str, Any], lags: Iterable[int]
) -> pd.DataFrame:
    matrices = np.asarray(contact_data["matrices"], dtype=bool)
    upper = np.triu_indices(matrices.shape[1], k=1)
    pair_contacts = matrices[:, upper[0], upper[1]]
    rows: list[dict[str, Any]] = []
    for lag in sorted({int(value) for value in lags if int(value) > 0}):
        if lag >= len(pair_contacts):
            continue
        before = pair_contacts[:-lag]
        after = pair_contacts[lag:]
        intersection = np.sum(before & after, axis=1)
        union = np.sum(before | after, axis=1)
        values = np.divide(
            intersection,
            union,
            out=np.full(len(union), np.nan, dtype=float),
            where=union > 0,
        )
        rows.append(
            {
                "lag_frames": lag,
                "mean_jaccard": float(np.nanmean(values)),
                "std_jaccard": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0,
                "comparisons": int(np.isfinite(values).sum()),
            }
        )
    if not rows:
        raise ValueError("No lag is smaller than the number of analyzed frames.")
    return pd.DataFrame(rows)


def numeric_tokens(contact_data: dict[str, Any]) -> pd.DataFrame:
    matrices = np.asarray(contact_data["matrices"], dtype=bool)
    sites = np.asarray(contact_data["sites"], dtype=str)
    frames = np.asarray(contact_data["frames"])
    times = np.asarray(contact_data["times_ps"], dtype=float)
    previous = matrices[:-1]
    current = matrices[1:]
    degree = current.sum(axis=2).astype(int)
    formed = ((~previous) & current).sum(axis=2).astype(int)
    broken = (previous & (~current)).sum(axis=2).astype(int)
    persistent = (previous & current).sum(axis=2).astype(int)
    n_intervals, n_sites = degree.shape
    result = pd.DataFrame(
        {
            "frame_index": np.repeat(frames[1:], n_sites),
            "time_ps": np.repeat(times[1:], n_sites),
            "site_id": np.tile(sites, n_intervals),
            "degree": degree.ravel(),
            "formed": formed.ravel(),
            "broken": broken.ravel(),
            "persistent": persistent.ravel(),
        }
    )
    result["token"] = [
        f"D{d:02d}_F{f:02d}_B{b:02d}_P{p:02d}"
        for d, f, b, p in zip(
            result["degree"],
            result["formed"],
            result["broken"],
            result["persistent"],
        )
    ]
    return result


def symbolize_tokens(
    tokens: pd.DataFrame,
    *,
    method: str = "quantile",
    degree_edges: Sequence[float] | None = None,
    turnover_edges: Sequence[float] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[float] | str]]:
    required = {"frame_index", "site_id", "degree", "formed", "broken", "persistent"}
    missing = required.difference(tokens.columns)
    if missing:
        raise ValueError("Token table is missing: " + ", ".join(sorted(missing)) + ".")
    result = tokens.copy()
    if not (
        result["degree"].to_numpy(int)
        == result["formed"].to_numpy(int) + result["persistent"].to_numpy(int)
    ).all():
        raise ValueError("Token identity failed: degree must equal formed + persistent.")
    union = (
        result["formed"].to_numpy(float)
        + result["broken"].to_numpy(float)
        + result["persistent"].to_numpy(float)
    )
    result["turnover"] = np.divide(
        result["formed"].to_numpy(float) + result["broken"].to_numpy(float),
        union,
        out=np.zeros_like(union),
        where=union > 0,
    )
    if method == "quantile":
        degree_values = np.quantile(result["degree"], [1 / 3, 2 / 3]).astype(float)
        turnover_values = np.quantile(result["turnover"], [1 / 3, 2 / 3]).astype(float)
    elif method == "manual":
        if degree_edges is None or turnover_edges is None:
            raise ValueError("Manual symbolization requires two degree and two turnover edges.")
        degree_values = np.asarray(degree_edges, dtype=float)
        turnover_values = np.asarray(turnover_edges, dtype=float)
        if len(degree_values) != 2 or len(turnover_values) != 2:
            raise ValueError("Manual symbolization requires exactly two edges per variable.")
        if not np.isfinite(degree_values).all() or not np.isfinite(turnover_values).all():
            raise ValueError("Manual symbol edges must be finite.")
        if degree_values[0] > degree_values[1] or turnover_values[0] > turnover_values[1]:
            raise ValueError("Manual symbol edges must be in ascending order.")
    else:
        raise ValueError("Symbolization method must be 'quantile' or 'manual'.")

    labels = np.asarray(["L", "M", "H"])
    degree_bin = np.searchsorted(degree_values, result["degree"].to_numpy(float), side="right")
    turnover_bin = np.searchsorted(
        turnover_values, result["turnover"].to_numpy(float), side="right"
    )
    result["symbol"] = [
        f"{labels[degree]}_{labels[turnover]}"
        for degree, turnover in zip(degree_bin, turnover_bin)
    ]
    return result, {
        "method": method,
        "degree_edges": degree_values.tolist(),
        "turnover_edges": turnover_values.tolist(),
    }


def _transition_stats(sequence_ids: np.ndarray, n_states: int) -> tuple[float, float, np.ndarray, np.ndarray]:
    before = sequence_ids[:, :-1].ravel()
    after = sequence_ids[:, 1:].ravel()
    counts = np.bincount(
        before * n_states + after, minlength=n_states * n_states
    ).reshape(n_states, n_states)
    total = int(counts.sum())
    if total == 0:
        raise ValueError("At least two symbolic observations per site are required.")
    probabilities = np.divide(
        counts,
        counts.sum(axis=1, keepdims=True),
        out=np.zeros_like(counts, dtype=float),
        where=counts.sum(axis=1, keepdims=True) > 0,
    )
    positive = probabilities > 0
    log_probabilities = np.zeros_like(probabilities)
    log_probabilities[positive] = np.log2(probabilities[positive])
    row_entropy = -(probabilities * log_probabilities).sum(axis=1)
    row_counts = counts.sum(axis=1)
    conditional_entropy = float(np.sum(row_entropy * row_counts) / total)
    stay = float(np.trace(counts) / total)
    return stay, conditional_entropy, counts, probabilities


def validate_symbolic_sequences(
    symbolic: pd.DataFrame,
    *,
    n_permutations: int = 200,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    required = {"frame_index", "site_id", "symbol"}
    missing = required.difference(symbolic.columns)
    if missing:
        raise ValueError("Symbolic table is missing: " + ", ".join(sorted(missing)) + ".")
    if int(n_permutations) < 20:
        raise ValueError("Use at least 20 null permutations.")
    if symbolic.duplicated(["site_id", "frame_index"]).any():
        raise ValueError("Symbolic table contains duplicate site/frame rows.")
    table = symbolic.pivot(index="site_id", columns="frame_index", values="symbol")
    if table.isna().any().any():
        raise ValueError("Every site must have a symbol at every analyzed frame.")
    unknown = set(pd.unique(table.to_numpy().ravel())).difference(SYMBOLS)
    if unknown:
        raise ValueError("Unknown symbolic states: " + ", ".join(sorted(map(str, unknown))) + ".")
    mapping = {symbol: index for index, symbol in enumerate(SYMBOLS)}
    sequence_ids = table.replace(mapping).to_numpy(dtype=int)
    real_stay, real_entropy, counts, probabilities = _transition_stats(
        sequence_ids, len(SYMBOLS)
    )

    rng = np.random.default_rng(int(random_state))
    null_stay = np.empty(int(n_permutations), dtype=float)
    null_entropy = np.empty(int(n_permutations), dtype=float)
    for permutation in range(int(n_permutations)):
        shuffled = np.asarray([rng.permutation(row) for row in sequence_ids])
        null_stay[permutation], null_entropy[permutation], _, _ = _transition_stats(
            shuffled, len(SYMBOLS)
        )
    stay_low, stay_high = np.percentile(null_stay, [2.5, 97.5])
    entropy_low, entropy_high = np.percentile(null_entropy, [2.5, 97.5])
    summary = pd.DataFrame(
        [
            {
                "real_stay": real_stay,
                "null_stay_mean": float(null_stay.mean()),
                "null_stay_low_95": float(stay_low),
                "null_stay_high_95": float(stay_high),
                "stay_empirical_p_upper": float(
                    (1 + np.sum(null_stay >= real_stay)) / (len(null_stay) + 1)
                ),
                "real_entropy_bits": real_entropy,
                "null_entropy_mean_bits": float(null_entropy.mean()),
                "null_entropy_low_95": float(entropy_low),
                "null_entropy_high_95": float(entropy_high),
                "entropy_empirical_p_lower": float(
                    (1 + np.sum(null_entropy <= real_entropy)) / (len(null_entropy) + 1)
                ),
                "n_sites": int(table.shape[0]),
                "n_observations_per_site": int(table.shape[1]),
                "n_permutations": int(n_permutations),
                "random_state": int(random_state),
            }
        ]
    )
    transition_counts = pd.DataFrame(counts, index=SYMBOLS, columns=SYMBOLS)
    transition_counts.index.name = "From"
    transition_counts = transition_counts.reset_index()
    transition_matrix = pd.DataFrame(probabilities, index=SYMBOLS, columns=SYMBOLS)
    transition_matrix.index.name = "From"
    transition_matrix = transition_matrix.reset_index()
    null_distribution = pd.DataFrame(
        {
            "permutation": np.arange(1, len(null_stay) + 1),
            "stay": null_stay,
            "entropy_bits": null_entropy,
        }
    )
    return {
        "validation_summary": summary,
        "transition_counts": transition_counts,
        "transition_matrix": transition_matrix,
        "null_distribution": null_distribution,
    }


def build_result_archive(result: dict[str, Any]) -> bytes:
    """Create a portable ZIP containing every tabular result and its settings."""

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key, value in result.items():
            if isinstance(value, pd.DataFrame):
                archive.writestr(f"{key}.csv", value.to_csv(index=False))
        metadata = result.get("metadata", {})
        thresholds = result.get("symbol_thresholds", {})
        archive.writestr(
            "analysis_manifest.json",
            json.dumps(
                {"metadata": metadata, "symbol_thresholds": thresholds},
                indent=2,
                default=str,
            ),
        )
    return buffer.getvalue()


def analyze_trajectory(
    topology_path: str | Path,
    trajectory_path: str | Path | None = None,
    *,
    selection: str = "all",
    grouping: str = "residues",
    beads_per_group: int = 13,
    start: int = 0,
    stop: int | None = None,
    stride: int = 1,
    use_pbc: bool = True,
    max_rows: int = 2_000_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract minimum inter-group distances from an MDAnalysis trajectory.

    MDAnalysis is imported lazily so synthetic and CSV workflows remain usable
    in lightweight environments.
    """

    try:
        import MDAnalysis as mda
        from MDAnalysis.lib.distances import distance_array
    except ImportError as exc:  # pragma: no cover - optional runtime dependency
        raise RuntimeError(
            "MDAnalysis is required for topology/trajectory uploads. Run setup.ps1 "
            "after installing the updated requirements."
        ) from exc

    topology = str(Path(topology_path))
    trajectory = str(Path(trajectory_path)) if trajectory_path is not None else None
    universe = mda.Universe(topology, trajectory) if trajectory else mda.Universe(topology)
    atoms = universe.select_atoms(selection.strip() or "all")
    if atoms.n_atoms == 0:
        raise ValueError("The MDAnalysis selection contains no atoms or beads.")

    local_groups: list[np.ndarray] = []
    site_rows: list[dict[str, Any]] = []
    if grouping == "fixed_size":
        size = int(beads_per_group)
        if size < 1 or atoms.n_atoms % size:
            raise ValueError(
                "For fixed-size grouping, the selected atom count must be divisible "
                "by beads per group."
            )
        for group_index, offset in enumerate(range(0, atoms.n_atoms, size)):
            local_groups.append(np.arange(offset, offset + size))
            site_rows.append(
                {
                    "site_id": f"G{group_index:03d}",
                    "grouping_key": group_index,
                    "n_atoms": size,
                }
            )
    elif grouping in {"residues", "segments"}:
        identifiers = atoms.resindices if grouping == "residues" else atoms.segindices
        for group_index, identifier in enumerate(pd.unique(identifiers)):
            positions = np.flatnonzero(identifiers == identifier)
            first = atoms[int(positions[0])]
            if grouping == "residues":
                label = f"{first.segid}:{first.resname}{first.resid}"
            else:
                label = str(first.segid or f"SEG{identifier}")
            local_groups.append(positions)
            site_rows.append(
                {
                    "site_id": label,
                    "grouping_key": int(identifier),
                    "n_atoms": int(len(positions)),
                }
            )
    else:
        raise ValueError("Grouping must be 'residues', 'segments', or 'fixed_size'.")

    n_sites = len(local_groups)
    if n_sites < 2:
        raise ValueError("The selected grouping produced fewer than two sites.")
    if n_sites > 300:
        raise ValueError("Interactive trajectory analysis is limited to 300 sites.")
    total_frames = len(universe.trajectory)
    start_value = max(0, int(start))
    stop_value = total_frames if stop is None else min(total_frames, int(stop))
    stride_value = max(1, int(stride))
    frame_indices = list(range(start_value, stop_value, stride_value))
    if len(frame_indices) < 2:
        raise ValueError("Select at least two trajectory frames.")
    pair_count = n_sites * (n_sites - 1) // 2
    if pair_count * len(frame_indices) > int(max_rows):
        raise ValueError(
            "The selected sites and frames would exceed the interactive limit of "
            f"{int(max_rows):,} pair-distance rows. Increase stride or reduce the selection."
        )

    records: list[dict[str, Any]] = []
    for frame_index in frame_indices:
        ts = universe.trajectory[frame_index]
        box = ts.dimensions if use_pbc and np.all(np.asarray(ts.dimensions[:3]) > 0) else None
        distances = distance_array(atoms.positions, atoms.positions, box=box) / 10.0
        for i, j in combinations(range(n_sites), 2):
            minimum = float(distances[np.ix_(local_groups[i], local_groups[j])].min())
            records.append(
                {
                    "frame": int(frame_index),
                    "time_ps": float(ts.time),
                    "site_i": site_rows[i]["site_id"],
                    "site_j": site_rows[j]["site_id"],
                    "distance_nm": minimum,
                }
            )
    return validate_distance_table(pd.DataFrame(records)), pd.DataFrame(site_rows)

