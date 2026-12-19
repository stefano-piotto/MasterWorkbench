from __future__ import annotations

import importlib.util
import io
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from .common import APP_ROOT, MASTER_ROOT, PROJECTS, tool_intro
from .polys_core import (
    SYMBOLS,
    SYMBOL_COLORS,
    analyze_trajectory,
    build_result_archive,
    contact_evolution,
    contact_matrices_from_distances,
    generate_synthetic_distances,
    lag_sensitivity,
    network_layout,
    numeric_tokens,
    pair_persistence,
    symbolize_tokens,
    turnover_series,
    validate_distance_table,
    validate_symbolic_sequences,
)


RESULTS_ZIP = MASTER_ROOT / "Polys_results.zip"
NOTEBOOKS = (
    MASTER_ROOT / "Polys_Google_Colab_Notebook.ipynb",
    MASTER_ROOT / "Polys_Google_Colab_Notebook (2).ipynb",
)
POLYS_MANUAL = APP_ROOT / "docs" / "POLYS_USER_GUIDE.md"
TEST_TRAJECTORY = APP_ROOT / "examples" / "polys" / "two_residue_trajectory.pdb"


@st.cache_data(show_spinner=False)
def load_poly_results(path: str | Path) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(Path(path)) as archive:
        for name in archive.namelist():
            if name.lower().endswith(".csv"):
                result[name] = pd.read_csv(io.BytesIO(archive.read(name)))
    return result


@st.cache_data(show_spinner=False)
def notebook_counts(path: str | Path) -> dict[str, int | str]:
    notebook_path = Path(path)
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = notebook.get("cells", [])
    return {
        "name": notebook_path.name,
        "cells": len(cells),
        "code": sum(cell.get("cell_type") == "code" for cell in cells),
        "markdown": sum(cell.get("cell_type") == "markdown" for cell in cells),
    }


@st.cache_data(show_spinner=False)
def synthetic_example() -> tuple[pd.DataFrame, pd.DataFrame]:
    return generate_synthetic_distances(n_frames=120, random_state=42)


def _parse_float_list(text: str, *, label: str) -> list[float]:
    try:
        values = [float(value.strip()) for value in text.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError(f"{label} must be a comma-separated numeric list.") from exc
    if not values or not np.isfinite(values).all():
        raise ValueError(f"{label} must contain finite values.")
    return values


def _parse_int_list(text: str, *, label: str) -> list[int]:
    try:
        values = [int(value.strip()) for value in text.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError(f"{label} must be a comma-separated integer list.") from exc
    if not values or min(values) < 1:
        raise ValueError(f"{label} must contain positive integers.")
    return values


def _clear_after_data() -> None:
    for key in ("poly_contacts", "poly_dynamics", "poly_symbols", "poly_validation"):
        st.session_state.pop(key, None)


def _clear_after_contacts() -> None:
    for key in ("poly_dynamics", "poly_symbols", "poly_validation"):
        st.session_state.pop(key, None)


def _clear_after_dynamics() -> None:
    for key in ("poly_symbols", "poly_validation"):
        st.session_state.pop(key, None)


def _set_distance_data(
    distances: pd.DataFrame,
    sites: pd.DataFrame,
    *,
    source: str,
    description: str,
    default_cutoff: float,
) -> None:
    validated = validate_distance_table(distances)
    st.session_state["poly_data"] = {
        "distances": validated,
        "sites": sites.copy(),
        "metadata": {
            "source": source,
            "description": description,
            "default_cutoff_nm": float(default_cutoff),
        },
    }
    # Give controls for every newly loaded dataset a fresh widget identity.
    # Otherwise Streamlit's browser-side widget cache can reapply values from
    # a previous analysis (including an empty sensitivity field).
    st.session_state["poly_data_revision"] = int(
        st.session_state.get("poly_data_revision", 0)
    ) + 1
    _clear_after_data()


def _navigation() -> str:
    has_data = st.session_state.get("poly_data") is not None
    has_contacts = st.session_state.get("poly_contacts") is not None
    has_dynamics = st.session_state.get("poly_dynamics") is not None
    has_symbols = st.session_state.get("poly_symbols") is not None
    has_validation = st.session_state.get("poly_validation") is not None
    sections = (
        ("Overview", "overview", True, "Workflow and packaged reference"),
        ("Data & Setup", "data", True, "Load synthetic, CSV, or trajectory data"),
        ("Contacts", "contacts", has_data, "Requires a validated distance table"),
        ("Dynamics", "dynamics", has_contacts, "Requires calculated contact matrices"),
        ("Symbolic States", "symbols", has_dynamics, "Requires contact dynamics"),
        ("Validation", "validation", has_symbols, "Requires symbolic sequences"),
        ("Results & Export", "results", has_validation, "Requires null-model validation"),
        ("User Guide", "guide", True, "Read the complete guide and worked examples"),
    )
    availability = {label: enabled for label, _, enabled, _ in sections}
    current = st.session_state.get("poly_section", "Overview")
    if current not in availability or not availability[current]:
        current = "Overview"
        st.session_state["poly_section"] = current
    st.caption("The notebook sequence is enforced. Grey sections unlock after the required calculation.")
    for row_start in range(0, len(sections), 4):
        row = sections[row_start : row_start + 4]
        columns = st.columns(4, gap="small")
        for column, (label, slug, enabled, help_text) in zip(columns, row):
            if column.button(
                label,
                key=f"poly_nav_{slug}",
                type="primary" if current == label else "secondary",
                disabled=not enabled,
                help=help_text,
                use_container_width=True,
            ):
                st.session_state["poly_section"] = label
                st.rerun()
    return current


def _reference_heatmap(frame: pd.DataFrame) -> alt.Chart:
    state_column = frame.columns[0]
    long = frame.melt(id_vars=[state_column], var_name="To", value_name="Probability").rename(
        columns={state_column: "From"}
    )
    return (
        alt.Chart(long)
        .mark_rect()
        .encode(
            x=alt.X("To:N", sort=list(SYMBOLS), title="To state"),
            y=alt.Y("From:N", sort=list(SYMBOLS), title="From state"),
            color=alt.Color("Probability:Q", scale=alt.Scale(scheme="oranges")),
            tooltip=["From:N", "To:N", alt.Tooltip("Probability:Q", format=".3f")],
        )
        .properties(height=340)
    )


def _render_overview() -> None:
    st.markdown("### From molecular motion to symbolic dynamics")
    st.markdown(
        "Polys converts a trajectory or a complete site-pair distance table into contact networks, "
        "network turnover, per-site numeric tokens, nine symbolic states, transition probabilities, and a "
        "within-site permutation control."
    )
    steps = (
        ("1", "Load", "Synthetic example, distance CSV, or MD trajectory"),
        ("2", "Contact", "Minimum-distance rule with explicit nm cutoff"),
        ("3", "Dynamics", "Persistence, Jaccard, formed and broken contacts"),
        ("4", "Tokenize", "Degree, formed, broken and persistent neighbours"),
        ("5", "Symbolize", "Low/medium/high connectivity and turnover"),
        ("6", "Validate", "Transition matrix versus shuffled sequences"),
    )
    columns = st.columns(3)
    for index, (number, title, body) in enumerate(steps):
        with columns[index % 3]:
            st.markdown(
                f"<div class='workflow-step'><strong>{number}. {title}</strong><span>{body}</span></div>",
                unsafe_allow_html=True,
            )
    st.warning(
        "A distance-defined contact is not automatically a hydrogen bond, ionic interaction, or chemically "
        "validated event. Site mapping, units, periodic boundaries, cutoffs, and temporal resolution must be "
        "validated for the system under study."
    )

    st.markdown("#### Packaged coarse-grained reference")
    st.caption(
        "These precomputed files come from the extended notebook's CG-fiber case. They are a reference output, "
        "not a substitute for re-running the pipeline on uploaded source files."
    )
    if RESULTS_ZIP.exists():
        frames = load_poly_results(RESULTS_ZIP)
        validation = frames["validation_summary.csv"].iloc[0]
        metrics = st.columns(4)
        metrics[0].metric("Symbolic observations", f"{len(frames['symbolic_sequences.csv']):,}")
        metrics[1].metric("Observed stay", f"{float(validation['real_stay']):.3f}")
        metrics[2].metric("Null stay", f"{float(validation['null_stay_mean']):.3f}")
        metrics[3].metric("Conditional entropy", f"{float(validation['real_entropy_bits']):.3f} bit")
        left, right = st.columns([1.2, 1])
        contacts = frames["contact_evolution.csv"]
        contact_columns = [column for column in contacts if column.startswith("contacts_")]
        long_contacts = contacts.melt(
            id_vars=["time_ps"], value_vars=contact_columns, var_name="Cutoff", value_name="Contacts"
        )
        with left:
            st.altair_chart(
                alt.Chart(long_contacts)
                .mark_line(strokeWidth=2)
                .encode(
                    x=alt.X("time_ps:Q", title="Time (ps)"),
                    y=alt.Y("Contacts:Q", scale=alt.Scale(zero=False)),
                    color=alt.Color("Cutoff:N"),
                    tooltip=["time_ps:Q", "Cutoff:N", "Contacts:Q"],
                )
                .properties(height=340)
                .interactive(),
                use_container_width=True,
            )
        with right:
            st.altair_chart(
                _reference_heatmap(frames["transition_matrix.csv"]), use_container_width=True
            )
    else:
        st.info("The packaged CG-fiber reference is not available.")


def _render_data() -> None:
    st.markdown("### Data and site setup")
    st.caption("Choose one input route. Loading new data clears downstream calculations in this browser session.")

    with st.container(border=True):
        st.markdown("#### Ready synthetic notebook example")
        st.write(
            "Six labelled sites, 120 frames, and 15 complete pair distances per frame. The data are synthetic "
            "and exist only to verify the workflow."
        )
        distances, sites = synthetic_example()
        first, second, third, fourth = st.columns(4)
        if first.button(
            "Load synthetic example", type="primary", key="poly_load_synthetic", use_container_width=True
        ):
            _set_distance_data(
                distances,
                sites,
                source="Synthetic notebook example",
                description="Six-site deterministic demonstration generated with random seed 42.",
                default_cutoff=0.55,
            )
            st.session_state["poly_data_notice"] = "Synthetic example loaded."
            st.rerun()
        second.download_button(
            "Download ready distance CSV",
            distances.to_csv(index=False),
            "polys_synthetic_distances.csv",
            "text/csv",
            key="poly_download_synthetic",
            use_container_width=True,
        )
        if third.button(
            "Load mini MD example",
            key="poly_load_md_example",
            use_container_width=True,
            disabled=importlib.util.find_spec("MDAnalysis") is None,
        ):
            try:
                extracted, site_map = analyze_trajectory(
                    TEST_TRAJECTORY,
                    selection="all",
                    grouping="residues",
                    use_pbc=False,
                )
                _set_distance_data(
                    extracted,
                    site_map,
                    source=TEST_TRAJECTORY.name,
                    description="Three-frame, two-residue PDB parsed through the real MDAnalysis route.",
                    default_cutoff=0.5,
                )
            except Exception as exc:
                st.error(f"Mini trajectory example failed: {exc}")
            else:
                st.session_state["poly_data_notice"] = "Mini MDAnalysis trajectory loaded."
                st.rerun()
        fourth.download_button(
            "Download mini MD PDB",
            TEST_TRAJECTORY.read_bytes(),
            TEST_TRAJECTORY.name,
            "chemical/x-pdb",
            key="poly_download_md_example",
            use_container_width=True,
        )

    with st.expander("Upload a complete pair-distance CSV"):
        st.markdown(
            "Required columns: `frame`, `site_i`, `site_j`, `distance_nm`. Optional: `time_ps`. Every frame must "
            "contain every unordered site pair exactly once."
        )
        upload = st.file_uploader("Distance CSV", type=["csv"], key="poly_distance_upload")
        if st.button(
            "Validate and use distance CSV",
            key="poly_use_distance_csv",
            disabled=upload is None,
        ):
            try:
                uploaded = pd.read_csv(io.BytesIO(upload.getvalue()))
                validated = validate_distance_table(uploaded)
                site_ids = sorted(set(validated["site_i"]).union(validated["site_j"]))
                uploaded_sites = pd.DataFrame({"site_id": site_ids})
                _set_distance_data(
                    validated,
                    uploaded_sites,
                    source=upload.name,
                    description="User-uploaded complete pair-distance table.",
                    default_cutoff=0.55,
                )
            except Exception as exc:
                st.error(f"Distance CSV not accepted: {exc}")
            else:
                st.session_state["poly_data_notice"] = f"Loaded {upload.name}."
                st.rerun()

    with st.expander("Extract distances from a molecular-dynamics trajectory"):
        st.markdown(
            "Upload a topology and, when needed, a trajectory supported by MDAnalysis. Coordinates are interpreted "
            "in Å by MDAnalysis and converted to nm. The distance between two sites is the minimum atom/bead distance."
        )
        if importlib.util.find_spec("MDAnalysis") is None:
            st.warning("MDAnalysis is not installed in the active environment. Run `setup.ps1` after updating dependencies.")
        topology = st.file_uploader(
            "Topology file", type=["pdb", "gro", "psf", "tpr", "prmtop", "mol2"], key="poly_topology"
        )
        trajectory = st.file_uploader(
            "Trajectory file (optional for multi-model topology files)",
            type=["xtc", "trr", "dcd", "nc", "lammpstrj", "pdb"],
            key="poly_trajectory",
        )
        selection = st.text_input("MDAnalysis atom selection", value="all", key="poly_selection")
        grouping_label = st.selectbox(
            "Site grouping",
            ["Residues", "Segments", "Fixed consecutive size"],
            key="poly_grouping_label",
        )
        grouping = {
            "Residues": "residues",
            "Segments": "segments",
            "Fixed consecutive size": "fixed_size",
        }[grouping_label]
        beads_per_group = st.number_input(
            "Atoms/beads per fixed group",
            min_value=1,
            value=13,
            step=1,
            disabled=grouping != "fixed_size",
            key="poly_beads_per_group",
        )
        range_columns = st.columns(3)
        start = range_columns[0].number_input("Start frame", min_value=0, value=0, step=1, key="poly_start")
        stop = range_columns[1].number_input(
            "Stop frame (0 = end)", min_value=0, value=0, step=1, key="poly_stop"
        )
        stride = range_columns[2].number_input("Stride", min_value=1, value=1, step=1, key="poly_stride")
        use_pbc = st.checkbox("Use periodic boundary conditions when box dimensions are available", value=True)
        default_cutoff = st.number_input(
            "Default contact cutoff after import (nm)", min_value=0.05, value=1.0, step=0.05
        )
        if st.button(
            "Extract complete pair distances",
            key="poly_run_trajectory",
            type="primary",
            disabled=topology is None or importlib.util.find_spec("MDAnalysis") is None,
        ):
            try:
                with st.spinner("Reading trajectory and calculating minimum inter-site distances…"):
                    with tempfile.TemporaryDirectory(prefix="polys_") as temporary:
                        topology_path = Path(temporary) / Path(topology.name).name
                        topology_path.write_bytes(topology.getvalue())
                        trajectory_path: Path | None = None
                        if trajectory is not None:
                            trajectory_path = Path(temporary) / Path(trajectory.name).name
                            trajectory_path.write_bytes(trajectory.getvalue())
                        extracted, site_map = analyze_trajectory(
                            topology_path,
                            trajectory_path,
                            selection=selection,
                            grouping=grouping,
                            beads_per_group=int(beads_per_group),
                            start=int(start),
                            stop=None if int(stop) == 0 else int(stop),
                            stride=int(stride),
                            use_pbc=bool(use_pbc),
                        )
                _set_distance_data(
                    extracted,
                    site_map,
                    source=f"{topology.name}" + (f" + {trajectory.name}" if trajectory else ""),
                    description=f"MDAnalysis selection '{selection}', grouped by {grouping_label.lower()}.",
                    default_cutoff=float(default_cutoff),
                )
            except Exception as exc:
                st.error(f"Trajectory analysis failed: {exc}")
            else:
                st.session_state["poly_data_notice"] = "Trajectory distances extracted successfully."
                st.rerun()

    data = st.session_state.get("poly_data")
    if data is None:
        st.info("Load one input to unlock Contacts.")
        return
    notice = st.session_state.pop("poly_data_notice", None)
    if notice:
        st.success(notice)
    distances = data["distances"]
    sites = data["sites"]
    metrics = st.columns(4)
    metrics[0].metric("Source", data["metadata"]["source"])
    metrics[1].metric("Frames", distances["frame"].nunique())
    metrics[2].metric("Sites", len(set(distances["site_i"]).union(distances["site_j"])))
    metrics[3].metric("Pair-distance rows", f"{len(distances):,}")
    st.caption(data["metadata"]["description"])
    with st.expander("Inspect validated distances and site map"):
        st.dataframe(distances.head(500), hide_index=True, use_container_width=True)
        st.dataframe(sites, hide_index=True, use_container_width=True)
    st.info("Input ready. Contacts is now available.")


def _network_chart(nodes: pd.DataFrame, edges: pd.DataFrame) -> alt.LayerChart:
    node_chart = alt.Chart(nodes).mark_circle(size=420, color="#0f766e").encode(
        x=alt.X("x:Q", axis=None, scale=alt.Scale(domain=[-1.2, 1.2])),
        y=alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[-1.2, 1.2])),
        size=alt.Size("persistent_degree:Q", legend=None, scale=alt.Scale(range=[180, 850])),
        tooltip=["site_id:N", "persistent_degree:Q", alt.Tooltip("weighted_degree:Q", format=".3f")],
    )
    labels = alt.Chart(nodes).mark_text(dy=-16, fontSize=12, fontWeight="bold").encode(
        x="x:Q", y="y:Q", text="site_id:N"
    )
    if edges.empty:
        return alt.layer(node_chart, labels).properties(height=420)
    edge_chart = alt.Chart(edges).mark_rule(color="#ed7d31", opacity=0.58).encode(
        x="x:Q",
        y="y:Q",
        x2="x2:Q",
        y2="y2:Q",
        strokeWidth=alt.StrokeWidth("persistence:Q", scale=alt.Scale(range=[0.6, 5]), legend=None),
        tooltip=["site_i:N", "site_j:N", alt.Tooltip("persistence:Q", format=".3f")],
    )
    return alt.layer(edge_chart, node_chart, labels).properties(height=420)


def _render_contacts() -> None:
    st.markdown("### Contact definition, persistence, and graph")
    st.caption("The primary cutoff defines the binary matrices used downstream. Additional cutoffs provide sensitivity curves.")
    data = st.session_state["poly_data"]
    default_cutoff = float(data["metadata"]["default_cutoff_nm"])
    if default_cutoff < 0.75:
        default_cutoffs = [
            max(0.05, default_cutoff - 0.10),
            default_cutoff,
            default_cutoff + 0.10,
        ]
    else:
        default_cutoffs = [
            default_cutoff - 0.20,
            default_cutoff,
            default_cutoff + 0.20,
        ]
    default_cutoffs_text = ", ".join(f"{value:g}" for value in default_cutoffs)
    revision = int(st.session_state.get("poly_data_revision", 0))
    controls = st.columns(3)
    cutoff = controls[0].number_input(
        "Primary cutoff (nm)",
        min_value=0.01,
        value=default_cutoff,
        step=0.05,
        key=f"poly_primary_cutoff_{revision}",
    )
    cutoffs_text = controls[1].text_input(
        "Sensitivity cutoffs (nm)",
        value=default_cutoffs_text,
        key=f"poly_cutoffs_text_{revision}",
    )
    persistence_threshold = controls[2].slider(
        "Persistent-edge threshold", 0.0, 1.0, 0.25, 0.05, key="poly_persistence_threshold"
    )
    if st.button("Calculate contacts and graph", type="primary", key="poly_run_contacts"):
        try:
            cutoffs = _parse_float_list(cutoffs_text, label="Sensitivity cutoffs")
            cutoffs.append(float(cutoff))
            with st.spinner("Building contact matrices and persistence graph…"):
                contact_data = contact_matrices_from_distances(
                    data["distances"], cutoff_nm=float(cutoff)
                )
                evolution = contact_evolution(data["distances"], cutoffs)
                persistence = pair_persistence(contact_data)
                nodes, edges = network_layout(
                    persistence,
                    threshold=float(persistence_threshold),
                    all_sites=contact_data["sites"],
                )
        except Exception as exc:
            st.error(f"Contact calculation failed: {exc}")
        else:
            st.session_state["poly_contacts"] = {
                "contact_data": contact_data,
                "contact_evolution": evolution,
                "pair_persistence": persistence,
                "network_nodes": nodes,
                "network_edges": edges,
                "persistence_threshold": float(persistence_threshold),
            }
            _clear_after_contacts()
            st.rerun()

    result = st.session_state.get("poly_contacts")
    if result is None:
        st.info("Run the contact calculation to unlock Dynamics.")
        return
    matrices = result["contact_data"]["matrices"]
    upper = np.triu_indices(matrices.shape[1], k=1)
    counts = matrices[:, upper[0], upper[1]].sum(axis=1)
    metrics = st.columns(4)
    metrics[0].metric("Primary cutoff", f"{result['contact_data']['cutoff_nm']:.3f} nm")
    metrics[1].metric("Mean contacts/frame", f"{counts.mean():.1f}")
    metrics[2].metric("Persistent edges", len(result["network_edges"]))
    metrics[3].metric("Never-contacting pairs", int((result["pair_persistence"]["persistence"] == 0).sum()))
    left, right = st.columns([1.15, 1])
    with left:
        evolution = result["contact_evolution"]
        contact_columns = [column for column in evolution if column.startswith("contacts_")]
        long = evolution.melt(
            id_vars=["frame", "time_ps"],
            value_vars=contact_columns,
            var_name="Cutoff",
            value_name="Contacts",
        )
        chart = (
            alt.Chart(long)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("time_ps:Q", title="Time (ps)"),
                y=alt.Y("Contacts:Q", scale=alt.Scale(zero=False)),
                color="Cutoff:N",
                tooltip=["frame:Q", "time_ps:Q", "Cutoff:N", "Contacts:Q"],
            )
            .properties(height=420, title="Contact evolution")
            .interactive()
        )
        st.altair_chart(chart, use_container_width=True)
    with right:
        st.altair_chart(
            _network_chart(result["network_nodes"], result["network_edges"]),
            use_container_width=True,
        )
    persistence_chart = (
        alt.Chart(result["pair_persistence"])
        .mark_bar(color="#0284c7")
        .encode(
            x=alt.X("persistence:Q", bin=alt.Bin(maxbins=20), title="Contact persistence"),
            y=alt.Y("count():Q", title="Site pairs"),
            tooltip=["count():Q"],
        )
        .properties(height=250)
    )
    st.altair_chart(persistence_chart, use_container_width=True)
    st.info("Contact matrices ready. Dynamics is now available.")


def _render_dynamics() -> None:
    st.markdown("### Network turnover and temporal resolution")
    st.caption("Compare consecutive networks and evaluate how Jaccard similarity changes with the observation lag.")
    lags_text = st.text_input("Lag values (frames)", value="1, 2, 5, 10, 20", key="poly_lags")
    if st.button("Calculate contact dynamics", type="primary", key="poly_run_dynamics"):
        try:
            lags = _parse_int_list(lags_text, label="Lag values")
            contact_data = st.session_state["poly_contacts"]["contact_data"]
            turnover = turnover_series(contact_data)
            sensitivity = lag_sensitivity(contact_data, lags)
        except Exception as exc:
            st.error(f"Dynamic analysis failed: {exc}")
        else:
            st.session_state["poly_dynamics"] = {
                "turnover_series": turnover,
                "lag_sensitivity": sensitivity,
            }
            _clear_after_dynamics()
            st.rerun()
    dynamics = st.session_state.get("poly_dynamics")
    if dynamics is None:
        st.info("Run the dynamic analysis to unlock Symbolic States.")
        return
    turnover = dynamics["turnover_series"]
    metrics = st.columns(4)
    metrics[0].metric("Mean consecutive Jaccard", f"{turnover['jaccard'].mean():.3f}")
    metrics[1].metric("Mean formed/interval", f"{turnover['formed'].mean():.1f}")
    metrics[2].metric("Mean broken/interval", f"{turnover['broken'].mean():.1f}")
    metrics[3].metric("Intervals", len(turnover))
    top, bottom = st.columns(2)
    with top:
        jaccard_chart = (
            alt.Chart(turnover)
            .mark_line(color="#0f766e", strokeWidth=2)
            .encode(
                x=alt.X("time_ps:Q", title="Time (ps)"),
                y=alt.Y("jaccard:Q", title="Consecutive-network Jaccard", scale=alt.Scale(domain=[0, 1])),
                tooltip=["frame:Q", "time_ps:Q", alt.Tooltip("jaccard:Q", format=".3f")],
            )
            .properties(height=330)
            .interactive()
        )
        st.altair_chart(jaccard_chart, use_container_width=True)
    with bottom:
        flow = turnover.melt(
            id_vars=["frame", "time_ps"], value_vars=["formed", "broken"], var_name="Event", value_name="Contacts"
        )
        flow_chart = (
            alt.Chart(flow)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("time_ps:Q", title="Time (ps)"),
                y="Contacts:Q",
                color=alt.Color("Event:N", scale=alt.Scale(range=["#0284c7", "#ed7d31"])),
                tooltip=["frame:Q", "Event:N", "Contacts:Q"],
            )
            .properties(height=330)
            .interactive()
        )
        st.altair_chart(flow_chart, use_container_width=True)
    lag_chart = (
        alt.Chart(dynamics["lag_sensitivity"])
        .mark_line(point=True, color="#ed7d31", strokeWidth=2)
        .encode(
            x=alt.X("lag_frames:Q", title="Lag (frames)"),
            y=alt.Y("mean_jaccard:Q", title="Mean Jaccard", scale=alt.Scale(domain=[0, 1])),
            tooltip=["lag_frames:Q", alt.Tooltip("mean_jaccard:Q", format=".3f"), "comparisons:Q"],
        )
        .properties(height=280)
    )
    st.altair_chart(lag_chart, use_container_width=True)
    st.info("Contact dynamics ready. Symbolic States is now available.")


def _render_symbols() -> None:
    st.markdown("### Numeric tokens and nine symbolic states")
    st.caption("Each site/frame transition is encoded by degree, formed, broken, persistent, and local turnover.")
    contact_data = st.session_state["poly_contacts"]["contact_data"]
    preview_tokens = numeric_tokens(contact_data)
    union = preview_tokens["formed"] + preview_tokens["broken"] + preview_tokens["persistent"]
    preview_turnover = np.divide(
        preview_tokens["formed"] + preview_tokens["broken"],
        union,
        out=np.zeros(len(preview_tokens), dtype=float),
        where=union > 0,
    )
    degree_defaults = np.quantile(preview_tokens["degree"], [1 / 3, 2 / 3])
    turnover_defaults = np.quantile(preview_turnover, [1 / 3, 2 / 3])
    method_label = st.radio(
        "Symbol thresholds",
        ["Notebook quantiles", "Manual thresholds"],
        horizontal=True,
        key="poly_symbol_method",
    )
    degree_edges: list[float] | None = None
    turnover_edges: list[float] | None = None
    if method_label == "Manual thresholds":
        columns = st.columns(4)
        degree_edges = [
            columns[0].number_input("Degree L/M edge", value=float(degree_defaults[0])),
            columns[1].number_input("Degree M/H edge", value=float(degree_defaults[1])),
        ]
        turnover_edges = [
            columns[2].number_input("Turnover L/M edge", value=float(turnover_defaults[0]), format="%.3f"),
            columns[3].number_input("Turnover M/H edge", value=float(turnover_defaults[1]), format="%.3f"),
        ]
    if st.button("Create symbolic sequences", type="primary", key="poly_run_symbols"):
        try:
            symbolic, thresholds = symbolize_tokens(
                preview_tokens,
                method="quantile" if method_label == "Notebook quantiles" else "manual",
                degree_edges=degree_edges,
                turnover_edges=turnover_edges,
            )
        except Exception as exc:
            st.error(f"Symbolization failed: {exc}")
        else:
            st.session_state["poly_symbols"] = {
                "numeric_tokens": preview_tokens,
                "symbolic_sequences": symbolic,
                "symbol_thresholds": thresholds,
            }
            st.session_state.pop("poly_validation", None)
            st.rerun()
    result = st.session_state.get("poly_symbols")
    if result is None:
        st.info("Create symbolic sequences to unlock Validation.")
        return
    symbolic = result["symbolic_sequences"]
    thresholds = result["symbol_thresholds"]
    metrics = st.columns(4)
    metrics[0].metric("Numeric observations", f"{len(symbolic):,}")
    metrics[1].metric("Distinct numeric tokens", result["numeric_tokens"]["token"].nunique())
    metrics[2].metric("Observed symbols", symbolic["symbol"].nunique())
    metrics[3].metric("Sites", symbolic["site_id"].nunique())
    st.caption(
        f"Degree edges: {thresholds['degree_edges'][0]:.3f}, {thresholds['degree_edges'][1]:.3f} · "
        f"Turnover edges: {thresholds['turnover_edges'][0]:.3f}, {thresholds['turnover_edges'][1]:.3f}"
    )
    frequency = (
        symbolic["symbol"].value_counts().reindex(SYMBOLS, fill_value=0).rename_axis("symbol").reset_index(name="count")
    )
    left, right = st.columns([0.72, 1.28])
    with left:
        frequency_chart = (
            alt.Chart(frequency)
            .mark_bar()
            .encode(
                x=alt.X("symbol:N", sort=list(SYMBOLS)),
                y="count:Q",
                color=alt.Color(
                    "symbol:N",
                    sort=list(SYMBOLS),
                    scale=alt.Scale(domain=list(SYMBOLS), range=[SYMBOL_COLORS[symbol] for symbol in SYMBOLS]),
                    legend=None,
                ),
                tooltip=["symbol:N", "count:Q"],
            )
            .properties(height=360)
        )
        st.altair_chart(frequency_chart, use_container_width=True)
    with right:
        site_order = list(pd.unique(symbolic["site_id"]))[:40]
        frame_order = sorted(symbolic["frame_index"].unique())[:150]
        stripe = symbolic.loc[
            symbolic["site_id"].isin(site_order) & symbolic["frame_index"].isin(frame_order)
        ]
        stripe_chart = (
            alt.Chart(stripe)
            .mark_rect()
            .encode(
                x=alt.X("frame_index:O", title="Frame", axis=alt.Axis(labels=False, ticks=False)),
                y=alt.Y("site_id:N", title="Site", sort=site_order),
                color=alt.Color(
                    "symbol:N",
                    sort=list(SYMBOLS),
                    scale=alt.Scale(domain=list(SYMBOLS), range=[SYMBOL_COLORS[symbol] for symbol in SYMBOLS]),
                ),
                tooltip=["site_id:N", "frame_index:Q", "symbol:N", "degree:Q", alt.Tooltip("turnover:Q", format=".3f")],
            )
            .properties(height=360)
        )
        st.altair_chart(stripe_chart, use_container_width=True)
    st.dataframe(symbolic.head(500), hide_index=True, use_container_width=True)
    st.info("Symbolic sequences ready. Validation is now available.")


def _transition_heatmap(frame: pd.DataFrame) -> alt.Chart:
    long = frame.melt(id_vars=["From"], var_name="To", value_name="Probability")
    return (
        alt.Chart(long)
        .mark_rect()
        .encode(
            x=alt.X("To:N", sort=list(SYMBOLS)),
            y=alt.Y("From:N", sort=list(SYMBOLS)),
            color=alt.Color("Probability:Q", scale=alt.Scale(scheme="blues")),
            tooltip=["From:N", "To:N", alt.Tooltip("Probability:Q", format=".3f")],
        )
        .properties(height=430)
    )


def _render_validation() -> None:
    st.markdown("### Transition statistics and shuffled-sequence control")
    st.caption("The null model independently permutes each site's sequence, preserving its symbol counts but removing temporal order.")
    controls = st.columns(2)
    permutations = controls[0].select_slider(
        "Null permutations", options=[20, 50, 100, 200, 500, 1000], value=200, key="poly_permutations"
    )
    random_state = controls[1].number_input("Random seed", value=42, step=1, key="poly_random_state")
    if st.button("Run transition and null-model validation", type="primary", key="poly_run_validation"):
        try:
            with st.spinner("Calculating transitions and shuffled controls…"):
                validation = validate_symbolic_sequences(
                    st.session_state["poly_symbols"]["symbolic_sequences"],
                    n_permutations=int(permutations),
                    random_state=int(random_state),
                )
        except Exception as exc:
            st.error(f"Validation failed: {exc}")
        else:
            st.session_state["poly_validation"] = validation
            st.rerun()
    result = st.session_state.get("poly_validation")
    if result is None:
        st.info("Run the validation to unlock Results & Export.")
        return
    summary = result["validation_summary"].iloc[0]
    metrics = st.columns(4)
    metrics[0].metric(
        "Observed stay",
        f"{summary['real_stay']:.3f}",
        delta=f"{summary['real_stay'] - summary['null_stay_mean']:+.3f} vs null",
    )
    metrics[1].metric("Stay empirical p", f"{summary['stay_empirical_p_upper']:.4f}")
    metrics[2].metric(
        "Observed entropy",
        f"{summary['real_entropy_bits']:.3f} bit",
        delta=f"{summary['real_entropy_bits'] - summary['null_entropy_mean_bits']:+.3f}",
    )
    metrics[3].metric("Entropy empirical p", f"{summary['entropy_empirical_p_lower']:.4f}")
    left, right = st.columns([1.05, 0.95])
    with left:
        st.altair_chart(_transition_heatmap(result["transition_matrix"]), use_container_width=True)
    with right:
        null = result["null_distribution"]
        entropy_hist = (
            alt.Chart(null)
            .mark_bar(color="#93c5fd", opacity=0.85)
            .encode(
                x=alt.X("entropy_bits:Q", bin=alt.Bin(maxbins=25), title="Null conditional entropy (bit)"),
                y=alt.Y("count():Q", title="Permutations"),
            )
        )
        real_rule = (
            alt.Chart(pd.DataFrame({"value": [summary["real_entropy_bits"]]}))
            .mark_rule(color="#dc2626", strokeWidth=3)
            .encode(x="value:Q")
        )
        st.altair_chart((entropy_hist + real_rule).properties(height=205), use_container_width=True)
        stay_hist = (
            alt.Chart(null)
            .mark_bar(color="#fdba74", opacity=0.85)
            .encode(
                x=alt.X("stay:Q", bin=alt.Bin(maxbins=25), title="Null stay probability"),
                y=alt.Y("count():Q", title="Permutations"),
            )
        )
        stay_rule = (
            alt.Chart(pd.DataFrame({"value": [summary["real_stay"]]}))
            .mark_rule(color="#dc2626", strokeWidth=3)
            .encode(x="value:Q")
        )
        st.altair_chart((stay_hist + stay_rule).properties(height=205), use_container_width=True)
    st.warning(
        "The permutation result tests temporal ordering relative to this specific null model. It does not prove a "
        "mechanism, equilibrium, causality, or predictive utility."
    )
    st.info("Validation complete. Results & Export is now available.")


def _collect_results() -> dict[str, Any]:
    data = st.session_state["poly_data"]
    contacts = st.session_state["poly_contacts"]
    dynamics = st.session_state["poly_dynamics"]
    symbols = st.session_state["poly_symbols"]
    validation = st.session_state["poly_validation"]
    return {
        "distance_table": data["distances"],
        "site_map": data["sites"],
        "contact_evolution": contacts["contact_evolution"],
        "pair_persistence": contacts["pair_persistence"],
        "network_nodes": contacts["network_nodes"],
        "network_edges": contacts["network_edges"],
        "turnover_series": dynamics["turnover_series"],
        "lag_sensitivity": dynamics["lag_sensitivity"],
        "numeric_tokens": symbols["numeric_tokens"],
        "symbolic_sequences": symbols["symbolic_sequences"],
        **validation,
        "symbol_thresholds": symbols["symbol_thresholds"],
        "metadata": {
            **data["metadata"],
            "primary_cutoff_nm": contacts["contact_data"]["cutoff_nm"],
            "persistence_threshold": contacts["persistence_threshold"],
        },
    }


def _render_results() -> None:
    st.markdown("### Complete Polys result package")
    result = _collect_results()
    summary = result["validation_summary"].iloc[0]
    metrics = st.columns(5)
    metrics[0].metric("Frames", result["distance_table"]["frame"].nunique())
    metrics[1].metric("Sites", result["symbolic_sequences"]["site_id"].nunique())
    metrics[2].metric("Symbolic rows", f"{len(result['symbolic_sequences']):,}")
    metrics[3].metric("Observed stay", f"{summary['real_stay']:.3f}")
    metrics[4].metric("Entropy", f"{summary['real_entropy_bits']:.3f} bit")
    table_names = [key for key, value in result.items() if isinstance(value, pd.DataFrame)]
    selected = st.selectbox("Result table", table_names, key="poly_result_table")
    frame = result[selected]
    st.caption(f"{len(frame):,} rows · {len(frame.columns):,} columns")
    st.dataframe(frame.head(1000), hide_index=True, use_container_width=True)
    downloads = st.columns(2)
    downloads[0].download_button(
        f"Download {selected}.csv",
        frame.to_csv(index=False),
        f"{selected}.csv",
        "text/csv",
        key="poly_download_selected_result",
        use_container_width=True,
    )
    downloads[1].download_button(
        "Download complete analysis ZIP",
        build_result_archive(result),
        "polys_analysis.zip",
        "application/zip",
        key="poly_download_analysis_zip",
        use_container_width=True,
    )

    with st.expander("Original notebooks and packaged CG-fiber reference"):
        notebook_columns = st.columns(len(NOTEBOOKS))
        for column, notebook_path in zip(notebook_columns, NOTEBOOKS):
            with column:
                if notebook_path.exists():
                    summary_notebook = notebook_counts(notebook_path)
                    st.markdown(f"**{summary_notebook['name']}**")
                    st.caption(
                        f"{summary_notebook['cells']} cells · {summary_notebook['code']} code · "
                        f"{summary_notebook['markdown']} markdown"
                    )
                    st.download_button(
                        "Download notebook",
                        notebook_path.read_bytes(),
                        notebook_path.name,
                        "application/x-ipynb+json",
                        key=f"poly_download_{notebook_path.name}",
                        use_container_width=True,
                    )
        if RESULTS_ZIP.exists():
            st.download_button(
                "Download packaged CG-fiber reference",
                RESULTS_ZIP.read_bytes(),
                RESULTS_ZIP.name,
                "application/zip",
                key="poly_download_reference_zip",
            )
    st.warning(
        "Archive files preserve calculations and settings, but scientific interpretation still requires validated "
        "site definitions, contact criteria, temporal sampling, and manual frame checks."
    )
    if st.button("Start a new Polys session", key="poly_start_new_session"):
        for key in (
            "poly_data",
            "poly_contacts",
            "poly_dynamics",
            "poly_symbols",
            "poly_validation",
        ):
            st.session_state.pop(key, None)
        st.session_state["poly_section"] = "Data & Setup"
        st.rerun()


def _render_manual() -> None:
    manual = POLYS_MANUAL.read_text(encoding="utf-8")
    marker = "<!-- SYNTHETIC_DOWNLOAD -->"
    before, after = manual.split(marker, maxsplit=1)
    st.markdown(before)
    distances, _ = synthetic_example()
    st.download_button(
        "Download ready synthetic distance CSV",
        distances.to_csv(index=False),
        "polys_synthetic_distances.csv",
        "text/csv",
        key="poly_guide_synthetic_download",
    )
    st.markdown(after)


def render_polys() -> None:
    tool_intro(PROJECTS[2], "Trajectory-state and contact analysis")
    section = _navigation()
    st.divider()
    if section == "Overview":
        _render_overview()
    elif section == "Data & Setup":
        _render_data()
    elif section == "Contacts":
        _render_contacts()
    elif section == "Dynamics":
        _render_dynamics()
    elif section == "Symbolic States":
        _render_symbols()
    elif section == "Validation":
        _render_validation()
    elif section == "Results & Export":
        _render_results()
    else:
        _render_manual()
