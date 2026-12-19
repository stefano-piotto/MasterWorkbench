"""MolParetoBO Studio — interactive web application on top of the project notebook."""

from __future__ import annotations

import html
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

from molpareto.core import (
    LOGP_TARGET,
    SEED_SMILES,
    build_candidate_pool,
    label_pareto,
    molecule_from_smiles,
    run_active_loop,
    score_smiles,
)
from molpareto.docking import (
    discover_targets,
    find_receptor_preparer,
    find_vina_executable,
    meeko_available,
    prepare_receptor_pdbqt,
    run_vina,
    save_target_upload,
    update_target_box,
    vina_version,
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
TARGETS = DATA / "targets"
DOCKING_RUNS = DATA / "docking_runs"

st.set_page_config(
    page_title="MolParetoBO Studio",
    page_icon="◫",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_styles() -> None:
    st.markdown(f"<style>{(ROOT / 'assets' / 'styles.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data
def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


@st.cache_data(show_spinner=False)
def cached_pool(
    smiles: str,
    generations: int,
    max_parents: int,
    qed_min: float,
    mw_min: float,
    mw_max: float,
    operators: tuple[str, ...],
) -> pd.DataFrame:
    return build_candidate_pool(
        smiles,
        generations=generations,
        max_parents=max_parents,
        qed_min=qed_min,
        mw_min=mw_min,
        mw_max=mw_max,
        operators=operators,
    )


@st.cache_data(show_spinner=False)
def cached_loop(
    pool: pd.DataFrame,
    initial_size: int,
    iterations: int,
    batch_size: int,
    alpha: float,
    beta: float,
    gamma: float,
) -> dict[str, pd.DataFrame]:
    return run_active_loop(
        pool,
        initial_size=initial_size,
        iterations=iterations,
        batch_size=batch_size,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )


@st.cache_data(show_spinner=False, ttl=60)
def cached_vina_version(executable: str) -> str:
    return vina_version(executable)


def sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup">
              <div class="brand-mark">M∿</div>
              <div><div class="brand-name">MolParetoBO</div><div class="brand-sub">Discovery Studio</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Workspace",
            ["Overview", "Design lab", "Molecule library", "Docking", "Model & methods"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown(
            """
            <div class="side-note">
              <b>Research prototype</b><br>
              Five transparent computational endpoints. Pareto fronts expose trade-offs instead of hiding them in one score.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("University of Salerno · AI for Drug Discovery")
    return page


def hero() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-grid"></div>
          <div class="eyebrow">Surrogate-assisted molecular optimization</div>
          <h1>Explore the trade-offs.<br>Keep the chemistry visible.</h1>
          <p>Generate interpretable analogues, evaluate five molecular objectives, and let Pareto selection reveal the candidates worth a closer look.</p>
          <div class="chip-row">
            <span class="chip"><span class="status-dot"></span> Local compute</span>
            <span class="chip">RDKit oracle</span>
            <span class="chip">Random Forest surrogate</span>
            <span class="chip">5 objectives</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_cards(items: list[tuple[str, str, str]]) -> None:
    cards = "".join(
        f'<div class="metric-card"><div class="label">{html.escape(label)}</div><div class="value">{html.escape(value)}</div><div class="delta">{html.escape(note)}</div></div>'
        for label, value, note in items
    )
    st.markdown(f'<div class="metric-grid">{cards}</div>', unsafe_allow_html=True)


def section_head(title: str, copy: str, eyebrow: str | None = None) -> None:
    eyebrow_html = f'<div class="eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    st.markdown(
        f'<div class="section-head"><div>{eyebrow_html}<h2>{html.escape(title)}</h2><p>{html.escape(copy)}</p></div></div>',
        unsafe_allow_html=True,
    )


def scatter_chart(frame: pd.DataFrame, x: str, y: str, *, height: int = 390) -> alt.Chart:
    labels = {
        "qed": "QED ↑",
        "sa": "Synthetic accessibility ↓",
        "logp": "logP (target 2.5)",
        "logs": "Predicted logS ↑",
        "tox": "Toxicity proxy ↓",
        "mw": "Molecular weight",
        "acquisition": "Acquisition score ↑",
    }
    chart_frame = frame.copy()
    if "on_front" not in chart_frame:
        chart_frame = label_pareto(chart_frame)
    chart_frame["front_label"] = np.where(chart_frame["on_front"], "Pareto front", "Candidate")
    return (
        alt.Chart(chart_frame)
        .mark_circle(opacity=0.84, stroke="white", strokeWidth=0.8)
        .encode(
            x=alt.X(f"{x}:Q", title=labels.get(x, x)),
            y=alt.Y(f"{y}:Q", title=labels.get(y, y)),
            size=alt.condition("datum.on_front", alt.value(130), alt.value(62)),
            color=alt.Color(
                "front_label:N",
                scale=alt.Scale(domain=["Pareto front", "Candidate"], range=["#ef6a47", "#1c9b8c"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("mutation:N", title="Mutation"),
                alt.Tooltip("smiles:N", title="SMILES"),
                alt.Tooltip("qed:Q", title="QED", format=".3f"),
                alt.Tooltip("sa:Q", title="SA", format=".3f"),
                alt.Tooltip("logp:Q", title="logP", format=".3f"),
                alt.Tooltip("logs:Q", title="logS", format=".3f"),
            ],
        )
        .properties(height=height)
        .interactive()
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#e7eeeb", labelColor="#667b7d", titleColor="#102a2f")
    )


def objective_distribution_chart(frame: pd.DataFrame) -> alt.FacetChart:
    metrics = ["qed", "sa", "logp", "logs", "tox", "mw"]
    chart_frame = frame.copy()
    chart_frame["front_label"] = np.where(chart_frame["on_front"], "Pareto front", "Candidate")
    long_frame = chart_frame.melt(
        id_vars="front_label",
        value_vars=metrics,
        var_name="objective",
        value_name="value",
    )
    return (
        alt.Chart(long_frame)
        .mark_bar(opacity=0.76)
        .encode(
            x=alt.X("value:Q", bin=alt.Bin(maxbins=24), title=None),
            y=alt.Y("count():Q", title="Molecules"),
            color=alt.Color(
                "front_label:N",
                scale=alt.Scale(domain=["Pareto front", "Candidate"], range=["#ef6a47", "#1c9b8c"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=["objective:N", "front_label:N", alt.Tooltip("count():Q", title="Molecules")],
        )
        .properties(width=210, height=155)
        .facet(column=alt.Column("objective:N", title=None), columns=3)
        .resolve_scale(x="independent")
        .interactive()
    )


def generation_yield_chart(frame: pd.DataFrame) -> alt.Chart:
    chart_frame = frame.copy()
    chart_frame["front_label"] = np.where(chart_frame["on_front"], "Pareto front", "Candidate")
    counts = (
        chart_frame.groupby(["generation", "front_label"], as_index=False)
        .size()
        .rename(columns={"size": "molecules"})
    )
    return (
        alt.Chart(counts)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("generation:O", title="Mutation generation"),
            y=alt.Y("molecules:Q", title="Evaluated molecules"),
            color=alt.Color(
                "front_label:N",
                scale=alt.Scale(domain=["Pareto front", "Candidate"], range=["#ef6a47", "#1c9b8c"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=["generation:O", "front_label:N", "molecules:Q"],
        )
        .properties(height=320)
        .interactive()
    )


def correlation_chart(frame: pd.DataFrame) -> alt.LayerChart:
    metrics = ["qed", "sa", "logp", "logs", "tox", "mw"]
    matrix = frame[metrics].corr().rename_axis("row").reset_index().melt(
        "row", var_name="column", value_name="correlation"
    )
    base = alt.Chart(matrix).encode(
        x=alt.X("column:N", title=None),
        y=alt.Y("row:N", title=None),
        tooltip=["row:N", "column:N", alt.Tooltip("correlation:Q", format=".3f")],
    )
    heatmap = base.mark_rect().encode(
        color=alt.Color(
            "correlation:Q",
            scale=alt.Scale(domain=[-1, 0, 1], range=["#ef6a47", "#f5f7f4", "#1c9b8c"]),
            legend=alt.Legend(title="Pearson r"),
        )
    )
    labels = base.mark_text(fontSize=12).encode(
        text=alt.Text("correlation:Q", format=".2f"),
        color=alt.condition("abs(datum.correlation) > 0.55", alt.value("white"), alt.value("#102a2f")),
    )
    return (heatmap + labels).properties(height=320).interactive()


def molecule_image(smiles: str, *, size: tuple[int, int] = (520, 320)):
    mol = molecule_from_smiles(smiles)
    return Draw.MolToImage(mol, size=size, legend="")


def set_seed_smiles(smiles: str) -> None:
    """Update the keyed widget before Streamlit instantiates it on the next run."""

    st.session_state["seed_smiles"] = smiles


def overview_page() -> None:
    hero()
    candidates = read_csv("pareto_labelled.csv")
    front = candidates[candidates["on_front"]]
    history = read_csv("optimization_history.csv")
    metric_cards(
        [
            ("Evaluated molecules", f"{len(candidates):,}", "Bundled study set"),
            ("Pareto candidates", f"{len(front):,}", f"{100 * len(front) / max(1, len(candidates)):.0f}% non-dominated"),
            ("Active-loop rounds", f"{len(history)}", "Surrogate retrained each round"),
            ("Objective endpoints", "5", "QED · SA · logP · logS · tox"),
        ]
    )

    section_head("The optimization loop", "A readable path from one seed to an evidence-rich decision set.", "How it works")
    st.markdown(
        """
        <div class="flow-grid">
          <div class="flow-step"><div class="flow-index">01</div><div class="flow-title">Seed</div><div class="flow-copy">Start from ibuprofen or paste a compatible SMILES.</div></div>
          <div class="flow-step"><div class="flow-index">02</div><div class="flow-title">Mutate</div><div class="flow-copy">Apply methyl and aromatic substitutions at valid sites.</div></div>
          <div class="flow-step"><div class="flow-index">03</div><div class="flow-title">Score</div><div class="flow-copy">Evaluate five transparent molecular endpoints.</div></div>
          <div class="flow-step"><div class="flow-index">04</div><div class="flow-title">Learn</div><div class="flow-copy">Fit a Morgan-fingerprint Random Forest surrogate.</div></div>
          <div class="flow-step"><div class="flow-index">05</div><div class="flow-title">Decide</div><div class="flow-copy">Acquire promising, uncertain, and diverse candidates.</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_head("Objective landscape", "Orange points form the current non-dominated set; hover to inspect a molecule.", "Project results")
    left, right = st.columns([1.55, 0.8], gap="large")
    with left:
        st.altair_chart(scatter_chart(candidates, "qed", "sa"), width="stretch")
    with right:
        st.markdown("### What the front means")
        st.write(
            "A front member cannot be improved in every objective at once by another evaluated molecule. It is a compromise—not automatically a drug candidate."
        )
        st.markdown(
            "<div class='science-note'><b>Read the axes carefully.</b> QED is maximized; synthetic accessibility is minimized. The live Design Lab keeps all five objectives in the Pareto calculation.</div>",
            unsafe_allow_html=True,
        )
        st.markdown("#### Front preview")
        preview = front.sort_values(["qed", "sa"], ascending=[False, True])[
            ["mutation", "qed", "sa", "logp", "logs"]
        ].head(6)
        st.dataframe(preview, hide_index=True, width="stretch")


def design_lab_page() -> None:
    st.markdown('<div class="eyebrow">Interactive workspace</div>', unsafe_allow_html=True)
    st.title("Design lab")
    st.caption("Build a local chemical neighbourhood, then spend the oracle budget where it matters.")

    if "seed_smiles" not in st.session_state:
        st.session_state.seed_smiles = SEED_SMILES

    input_col, preview_col = st.columns([1.25, 0.75], gap="large")
    with input_col:
        st.markdown("### 1 · Choose a seed")
        seed_smiles = st.text_area(
            "SMILES",
            key="seed_smiles",
            height=92,
            help="The bundled mutation operators work best with small aromatic molecules.",
        )
        ex1, ex2, ex3 = st.columns(3)
        ex1.button("Ibuprofen", width="stretch", on_click=set_seed_smiles, args=(SEED_SMILES,))
        ex2.button(
            "Naproxen",
            width="stretch",
            on_click=set_seed_smiles,
            args=("COc1ccc2cc(C(C)C(=O)O)ccc2c1",),
        )
        ex3.button(
            "Aspirin",
            width="stretch",
            on_click=set_seed_smiles,
            args=("CC(=O)Oc1ccccc1C(=O)O",),
        )
    with preview_col:
        st.markdown("### Seed preview")
        try:
            seed_score = score_smiles(seed_smiles, name="Seed")
            st.image(molecule_image(seed_smiles, size=(460, 250)), width="stretch")
            mini = st.columns(3)
            mini[0].metric("QED", f"{seed_score['qed']:.3f}")
            mini[1].metric("logP", f"{seed_score['logp']:.2f}")
            mini[2].metric("MW", f"{seed_score['mw']:.1f}")
        except ValueError as exc:
            st.error(str(exc))

    st.markdown("### 2 · Configure the search")
    settings_a, settings_b, settings_c = st.columns(3, gap="large")
    with settings_a:
        generations = st.slider(
            "Mutation generations",
            1,
            20,
            2,
            help="A beam search expands only the best parent molecules at each generation. High values can take substantially longer.",
        )
        max_parents = st.slider("Parents per generation", 2, 12, 6)
        operators = st.multiselect(
            "Mutation operators",
            ["methyl_add", "methyl_remove", "ring_F", "ring_Cl", "ring_OH", "ring_Me"],
            default=["methyl_add", "methyl_remove", "ring_F", "ring_Cl", "ring_OH", "ring_Me"],
        )
    with settings_b:
        qed_min = st.slider("Minimum QED", 0.0, 0.8, 0.30, 0.05)
        mw_range = st.slider("Molecular-weight window", 80, 650, (150, 450), 10)
        initial_size = st.slider("Initial oracle labels", 4, 30, 12)
    with settings_c:
        iterations = st.slider("Active-learning rounds", 1, 8, 4)
        batch_size = st.slider("Batch size", 1, 10, 4)
        alpha = st.slider("Quality weight", 0.0, 1.0, 0.50, 0.05)
        beta = st.slider("Uncertainty weight", 0.0, 1.0, 0.30, 0.05)
        gamma = st.slider("Diversity weight", 0.0, 1.0, 0.20, 0.05)

    total_weight = alpha + beta + gamma
    if total_weight <= 0:
        st.warning("At least one acquisition weight must be above zero.")
    run = st.button("Run Pareto optimization", type="primary", width="stretch", disabled=not operators or total_weight <= 0)

    if run:
        try:
            with st.spinner("Generating analogues, fitting the surrogate, and updating the Pareto front…"):
                pool = cached_pool(
                    seed_smiles,
                    generations,
                    max_parents,
                    qed_min,
                    float(mw_range[0]),
                    float(mw_range[1]),
                    tuple(operators),
                )
                normalized = (alpha / total_weight, beta / total_weight, gamma / total_weight)
                result = cached_loop(
                    pool,
                    initial_size,
                    iterations,
                    batch_size,
                    *normalized,
                )
                st.session_state.optimization_result = result
                st.session_state.optimization_seed = seed_smiles
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))

    if "optimization_result" not in st.session_state:
        st.info("Configure the search and run the optimization to create a live candidate portfolio.")
        return

    result = st.session_state.optimization_result
    labelled = result["labelled"]
    front = labelled[labelled["on_front"]]
    history = result["history"]
    pool = result["pool"]
    section_head("Optimization result", "The portfolio below contains oracle-evaluated candidates selected by the active loop.", "Live run")
    metric_cards(
        [
            ("Generated", f"{len(pool):,}", "Suitable unique molecules"),
            ("Oracle labelled", f"{len(labelled):,}", f"{len(result['remaining']):,} held back"),
            ("Pareto front", f"{len(front):,}", "Five-objective front"),
            ("Final hypervolume", f"{history.iloc[-1]['hypervolume']:.3f}", "QED / −SA monitor"),
        ]
    )

    landscape_tab, candidates_tab, progress_tab, diagnostics_tab = st.tabs(
        ["Objective landscape", "Candidate inspector", "Loop progress", "Diagnostics"]
    )
    with landscape_tab:
        controls = st.columns([0.28, 0.28, 0.44])
        x_axis = controls[0].selectbox("X axis", ["qed", "logp", "logs", "sa", "mw"], index=0)
        y_axis = controls[1].selectbox("Y axis", ["sa", "qed", "logs", "logp", "mw"], index=0)
        controls[2].markdown(
            "<div class='science-note'>Pareto membership still uses all five objectives, regardless of the two axes displayed here.</div>",
            unsafe_allow_html=True,
        )
        st.caption("Zoom with the mouse wheel or trackpad; drag to pan; double-click to reset the view.")
        st.altair_chart(scatter_chart(labelled, x_axis, y_axis, height=470), width="stretch")
    with candidates_tab:
        ranked = labelled.sort_values(["on_front", "qed", "sa"], ascending=[False, False, True]).reset_index(drop=True)
        labels = [f"{'●' if row.on_front else '○'} {row.mutation} · QED {row.qed:.3f}" for row in ranked.itertuples()]
        selected_label = st.selectbox("Inspect a candidate", labels)
        selected = ranked.iloc[labels.index(selected_label)]
        mol_col, data_col = st.columns([0.8, 1.2], gap="large")
        with mol_col:
            st.image(molecule_image(selected["smiles"]), width="stretch")
            st.markdown(f'<div class="molecule-title">{html.escape(selected["smiles"])}</div>', unsafe_allow_html=True)
        with data_col:
            st.markdown(f"### {selected['mutation']}")
            st.caption(f"Generation {int(selected['generation'])} · {selected['status']}")
            cols = st.columns(5)
            cols[0].metric("QED ↑", f"{selected['qed']:.3f}")
            cols[1].metric("SA ↓", f"{selected['sa']:.2f}")
            cols[2].metric("logP", f"{selected['logp']:.2f}")
            cols[3].metric("logS ↑", f"{selected['logs']:.2f}")
            cols[4].metric("Tox ↓", f"{selected['tox']:.2f}")
            st.dataframe(
                ranked[["status", "mutation", "generation", "qed", "sa", "logp", "logs", "tox", "mw"]],
                hide_index=True,
                width="stretch",
                height=270,
            )
            st.download_button(
                "Download evaluated candidates (CSV)",
                labelled.to_csv(index=False),
                file_name="molparetobo_evaluated_candidates.csv",
                mime="text/csv",
                width="stretch",
            )
    with progress_tab:
        left, right = st.columns([1.25, 0.75], gap="large")
        with left:
            long_history = history.melt(
                id_vars="iteration",
                value_vars=["front_size", "labelled"],
                var_name="measure",
                value_name="count",
            )
            progress_chart = (
                alt.Chart(long_history)
                .mark_line(point=True, strokeWidth=3)
                .encode(
                    x=alt.X("iteration:O", title="Active-learning round"),
                    y=alt.Y("count:Q", title="Molecules"),
                    color=alt.Color(
                        "measure:N",
                        scale=alt.Scale(domain=["front_size", "labelled"], range=["#ef6a47", "#1c9b8c"]),
                        legend=alt.Legend(title=None, orient="top"),
                    ),
                    tooltip=["iteration", "measure", "count"],
                )
                .properties(height=360)
                .interactive()
            )
            st.altair_chart(progress_chart, width="stretch")
        with right:
            st.markdown("#### Acquired batches")
            st.dataframe(
                history[["iteration", "labelled", "front_size", "mean_acquisition", "batch"]],
                hide_index=True,
                width="stretch",
                height=360,
            )
    with diagnostics_tab:
        st.markdown("#### Objective distributions")
        st.caption("Compare the evaluated portfolio with its non-dominated subset. All plots support wheel/trackpad zoom and drag-to-pan.")
        st.altair_chart(objective_distribution_chart(labelled), width="stretch")
        yield_col, correlation_col = st.columns(2, gap="large")
        with yield_col:
            st.markdown("#### Generation yield")
            st.altair_chart(generation_yield_chart(labelled), width="stretch")
        with correlation_col:
            st.markdown("#### Property correlations")
            st.altair_chart(correlation_chart(labelled), width="stretch")


def library_page() -> None:
    st.markdown('<div class="eyebrow">Search & compare</div>', unsafe_allow_html=True)
    st.title("Molecule library")
    st.caption("Browse the complete scored neighbourhood bundled with the original MolParetoBO study.")

    frame = read_csv("pareto_labelled.csv")
    query_col, filter_col, front_col = st.columns([1.4, 0.8, 0.8])
    query = query_col.text_input("Search mutation or SMILES", placeholder="e.g. ring_Cl or C(=O)O")
    qed_cutoff = filter_col.slider("Minimum QED", 0.0, 1.0, 0.0, 0.05)
    front_only = front_col.toggle("Pareto front only", value=False)

    filtered = frame[frame["qed"] >= qed_cutoff].copy()
    if query:
        mask = filtered["mutation"].astype(str).str.contains(query, case=False, regex=False) | filtered["smiles"].astype(str).str.contains(query, case=False, regex=False)
        filtered = filtered[mask]
    if front_only:
        filtered = filtered[filtered["on_front"]]

    metric_cards(
        [
            ("Matches", f"{len(filtered):,}", "Current filters"),
            ("On front", f"{int(filtered['on_front'].sum()):,}", "Non-dominated"),
            ("Best QED", f"{filtered['qed'].max():.3f}" if len(filtered) else "—", "Higher is better"),
            ("Median SA", f"{filtered['sa'].median():.2f}" if len(filtered) else "—", "Lower is better"),
        ]
    )

    if filtered.empty:
        st.warning("No molecules match these filters.")
        return

    chart_col, inspector_col = st.columns([1.35, 0.65], gap="large")
    with chart_col:
        st.altair_chart(scatter_chart(filtered, "qed", "logs", height=420), width="stretch")
    with inspector_col:
        options = [f"{row.mutation} · {row.smiles}" for row in filtered.head(200).itertuples()]
        selected_option = st.selectbox("Quick inspect", options)
        selected = filtered.iloc[options.index(selected_option)]
        st.image(molecule_image(selected["smiles"], size=(420, 265)), width="stretch")
        st.markdown(f"**{selected['mutation']}**")
        st.caption(f"QED {selected['qed']:.3f} · SA {selected['sa']:.2f} · logP {selected['logp']:.2f}")

    table = filtered[["on_front", "mutation", "smiles", "qed", "sa", "logp", "logs", "tox", "mw"]].sort_values(["on_front", "qed"], ascending=[False, False])
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=430,
        column_config={
            "on_front": st.column_config.CheckboxColumn("Pareto"),
            "qed": st.column_config.NumberColumn("QED ↑", format="%.3f"),
            "sa": st.column_config.NumberColumn("SA ↓", format="%.2f"),
            "logp": st.column_config.NumberColumn("logP", format="%.2f"),
            "logs": st.column_config.NumberColumn("logS ↑", format="%.2f"),
            "tox": st.column_config.NumberColumn("Tox ↓", format="%.2f"),
            "mw": st.column_config.NumberColumn("MW", format="%.1f"),
        },
    )
    st.download_button(
        "Export current view",
        table.to_csv(index=False),
        file_name="molparetobo_library.csv",
        mime="text/csv",
    )


def docking_page() -> None:
    st.markdown('<div class="eyebrow">Structure-based evaluation</div>', unsafe_allow_html=True)
    st.title("Docking")
    st.caption("Select a persistent receptor target, define its search box, and run AutoDock Vina locally.")

    with st.expander("Add receptors to the target registry", expanded=not bool(discover_targets(TARGETS))):
        st.write(
            "Upload one or more PDB/PDBQT files. They remain available in the target list on later sessions. "
            "Files copied directly into `data/targets` are discovered automatically."
        )
        uploaded_targets = st.file_uploader(
            "Receptor files",
            type=["pdb", "pdbqt"],
            accept_multiple_files=True,
            help="PDBQT is directly accepted by Vina. PDB is stored in the registry and must be prepared first.",
        )
        target_name = st.text_input(
            "Display name (optional)",
            help="For multiple files, the original file stem is appended to this name.",
        )
        upload_box_a, upload_box_b = st.columns(2, gap="large")
        with upload_box_a:
            st.markdown("##### Default box center (Å)")
            up_center_cols = st.columns(3)
            up_center = [
                up_center_cols[index].number_input(axis, value=0.0, step=1.0, key=f"upload_center_{axis}")
                for index, axis in enumerate(("X", "Y", "Z"))
            ]
        with upload_box_b:
            st.markdown("##### Default box size (Å)")
            up_size_cols = st.columns(3)
            up_size = [
                up_size_cols[index].number_input(
                    axis, min_value=1.0, value=20.0, step=1.0, key=f"upload_size_{axis}"
                )
                for index, axis in enumerate(("X", "Y", "Z"))
            ]
        target_notes = st.text_input("Notes (optional)", placeholder="Protein, chain, binding site, preparation state…")
        if st.button("Save in target registry", type="primary", disabled=not uploaded_targets):
            try:
                for uploaded in uploaded_targets:
                    display_name = target_name.strip()
                    if display_name and len(uploaded_targets) > 1:
                        display_name = f"{display_name} — {Path(uploaded.name).stem}"
                    save_target_upload(
                        TARGETS,
                        original_filename=uploaded.name,
                        content=uploaded.getvalue(),
                        display_name=display_name,
                        center=up_center,
                        size=up_size,
                        notes=target_notes,
                    )
                st.success(f"Saved {len(uploaded_targets)} target file(s).")
                st.rerun()
            except (OSError, ValueError) as exc:
                st.error(str(exc))

    targets = discover_targets(TARGETS)
    if not targets:
        st.info("No receptor targets are registered yet. Upload a PDB/PDBQT above or copy one into `data/targets`.")
        return

    section_head("1 · Select the target", "Targets are local files; the registry keeps their search-box coordinates.")
    target_by_id = {str(target["id"]): target for target in targets}
    target_id = st.selectbox(
        "Target",
        list(target_by_id),
        format_func=lambda value: (
            f"{target_by_id[value]['name']} · {target_by_id[value]['format']} · "
            f"{'Vina ready' if target_by_id[value]['ready'] else 'preparation required'}"
        ),
    )
    target = target_by_id[target_id]
    status_col, path_col = st.columns([0.35, 0.65])
    with status_col:
        if target["ready"]:
            st.success("PDBQT receptor · ready for Vina")
        else:
            st.warning("PDB source · PDBQT preparation required")
    with path_col:
        st.caption(f"Local receptor: `{target['path']}`")
        if target.get("notes"):
            st.caption(str(target["notes"]))

    box_center_col, box_size_col = st.columns(2, gap="large")
    with box_center_col:
        st.markdown("##### Search-box center (Å)")
        center_cols = st.columns(3)
        center = [
            center_cols[index].number_input(
                axis,
                value=float(target["center"][index]),
                step=1.0,
                key=f"center_{target_id}_{axis}",
            )
            for index, axis in enumerate(("X", "Y", "Z"))
        ]
    with box_size_col:
        st.markdown("##### Search-box size (Å)")
        size_cols = st.columns(3)
        size = [
            size_cols[index].number_input(
                axis,
                min_value=1.0,
                value=float(target["size"][index]),
                step=1.0,
                key=f"size_{target_id}_{axis}",
            )
            for index, axis in enumerate(("X", "Y", "Z"))
        ]
    if st.button("Save box for this target", key=f"save_box_{target_id}"):
        try:
            update_target_box(target, center, size)
            st.success("Search box saved in the target registry.")
        except (OSError, ValueError) as exc:
            st.error(str(exc))

    meeko_ok, meeko_detail = meeko_available()
    preparer = find_receptor_preparer()
    if not target["ready"]:
        st.info(
            "Vina does not consume a plain PDB receptor. Meeko can parameterize this file, but the input still needs "
            "scientifically appropriate hydrogens, protonation, retained cofactors/waters, and residue assignments."
        )
        if st.button(
            "Prepare selected PDB with Meeko",
            key=f"prepare_{target_id}",
            disabled=not (meeko_ok and preparer),
        ):
            try:
                with st.spinner("Preparing the receptor and validating residue templates…"):
                    prepared = prepare_receptor_pdbqt(target, center=center, size=size, preparer=preparer)
                st.success(f"Prepared {prepared['name']}.")
                st.rerun()
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(f"Receptor preparation failed: {exc}")

    section_head("2 · Choose the ligand", "Use an evaluated Pareto candidate or provide a SMILES directly.")
    ligand_source = st.radio("Ligand source", ["Candidate portfolio", "Manual SMILES"], horizontal=True)
    if ligand_source == "Candidate portfolio":
        if "optimization_result" in st.session_state:
            candidates = st.session_state.optimization_result["labelled"].copy()
            portfolio_note = "Current Design Lab run"
        else:
            candidates = read_csv("pareto_labelled.csv").copy()
            portfolio_note = "Bundled MolParetoBO study"
        candidates = candidates.drop_duplicates("smiles").reset_index(drop=True)
        if "on_front" in candidates:
            candidates = candidates.sort_values(["on_front", "qed"], ascending=[False, False]).reset_index(drop=True)
        selected_candidate = st.selectbox(
            "Ligand",
            range(len(candidates)),
            format_func=lambda index: (
                f"{'●' if bool(candidates.iloc[index].get('on_front', False)) else '○'} "
                f"{candidates.iloc[index]['mutation']} · QED {float(candidates.iloc[index]['qed']):.3f} · "
                f"{candidates.iloc[index]['smiles']}"
            ),
        )
        ligand_smiles = str(candidates.iloc[selected_candidate]["smiles"])
        st.caption(portfolio_note)
    else:
        ligand_smiles = st.text_area("Ligand SMILES", value=SEED_SMILES, height=92)

    ligand_valid = True
    try:
        ligand_score = score_smiles(ligand_smiles, name="Docking ligand")
        ligand_preview, ligand_data = st.columns([0.35, 0.65], gap="large")
        with ligand_preview:
            st.image(molecule_image(ligand_smiles, size=(420, 230)), width="stretch")
        with ligand_data:
            ligand_metrics = st.columns(4)
            ligand_metrics[0].metric("QED", f"{ligand_score['qed']:.3f}")
            ligand_metrics[1].metric("MW", f"{ligand_score['mw']:.1f}")
            ligand_metrics[2].metric("logP", f"{ligand_score['logp']:.2f}")
            ligand_metrics[3].metric("Rotatable", f"{int(ligand_score['rotatable_bonds'])}")
            st.code(ligand_smiles, language=None)
    except ValueError as exc:
        ligand_valid = False
        st.error(str(exc))

    section_head("3 · Run local Vina", "The app launches your local executable and keeps every input, pose, and log on disk.")
    detected_vina = find_vina_executable(project_root=ROOT) or ""
    configured_vina = st.text_input(
        "Vina executable",
        value=detected_vina,
        placeholder=r"C:\path\to\vina.exe",
        help="Also detected from PATH, VINA_EXECUTABLE, tools/vina.exe, bin/vina.exe, or the project root.",
    )
    resolved_vina = find_vina_executable(configured_vina, project_root=ROOT)
    engine_col, prep_col = st.columns(2)
    with engine_col:
        if resolved_vina:
            try:
                st.success(f"{cached_vina_version(resolved_vina)} · {resolved_vina}")
            except RuntimeError as exc:
                st.error(str(exc))
                resolved_vina = None
        else:
            st.warning("AutoDock Vina was not found. Enter the absolute path to vina.exe.")
    with prep_col:
        if meeko_ok:
            st.success(f"Meeko {meeko_detail} · ligand preparation ready")
        else:
            st.error(f"Meeko is unavailable: {meeko_detail}")

    parameter_cols = st.columns(4)
    exhaustiveness = parameter_cols[0].slider("Exhaustiveness", 1, 64, 8)
    num_modes = parameter_cols[1].slider("Binding modes", 1, 20, 9)
    cpu_limit = max(1, min(os.cpu_count() or 1, 32))
    cpu = parameter_cols[2].slider("CPU threads", 1, cpu_limit, min(4, cpu_limit))
    random_seed = parameter_cols[3].number_input("Random seed", min_value=0, value=2026, step=1)
    can_run = bool(resolved_vina and target["ready"] and meeko_ok and ligand_valid)
    run_docking = st.button(
        "Run docking",
        type="primary",
        width="stretch",
        disabled=not can_run,
        help=None if can_run else "A ready PDBQT target, valid ligand, Meeko, and local Vina executable are required.",
    )
    if run_docking:
        try:
            with st.spinner("Preparing the ligand and running AutoDock Vina locally…"):
                docking_result = run_vina(
                    executable=str(resolved_vina),
                    receptor_pdbqt=Path(str(target["path"])),
                    ligand_smiles=ligand_smiles,
                    target_name=str(target["name"]),
                    center=center,
                    size=size,
                    output_root=DOCKING_RUNS,
                    exhaustiveness=exhaustiveness,
                    num_modes=num_modes,
                    cpu=cpu,
                    seed=int(random_seed),
                )
            st.session_state.docking_result = docking_result
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Docking failed: {exc}")

    if "docking_result" not in st.session_state:
        st.info("Configure a Vina-ready target and run docking to generate poses and affinities.")
        return

    docking_result = st.session_state.docking_result
    st.markdown("### Docking result")
    st.caption(f"Run {docking_result['run_id']} · target {docking_result['target']} · {docking_result['run_dir']}")
    scores = pd.DataFrame(docking_result["scores"])
    if scores.empty:
        st.warning("Vina produced a pose file, but its affinity table could not be parsed from stdout.")
    else:
        result_metric, result_chart = st.columns([0.3, 0.7], gap="large")
        with result_metric:
            best = scores.sort_values("affinity_kcal_mol").iloc[0]
            st.metric("Best affinity", f"{best['affinity_kcal_mol']:.2f} kcal/mol")
            st.metric("Returned modes", f"{len(scores)}")
        with result_chart:
            affinity_chart = (
                alt.Chart(scores)
                .mark_bar(color="#1c9b8c", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("mode:O", title="Binding mode"),
                    y=alt.Y("affinity_kcal_mol:Q", title="Vina affinity (kcal/mol)"),
                    tooltip=["mode", "affinity_kcal_mol", "rmsd_lb", "rmsd_ub"],
                )
                .properties(height=260)
                .interactive()
            )
            st.altair_chart(affinity_chart, width="stretch")
        st.dataframe(scores, hide_index=True, width="stretch")

    downloads = st.columns(3)
    pose_path = Path(str(docking_result["pose_path"]))
    stdout_path = Path(str(docking_result["stdout_path"]))
    run_metadata = Path(str(docking_result["run_dir"])) / "run.json"
    if pose_path.is_file():
        downloads[0].download_button(
            "Download poses (PDBQT)", pose_path.read_bytes(), file_name=f"{docking_result['run_id']}_poses.pdbqt"
        )
    if stdout_path.is_file():
        downloads[1].download_button(
            "Download Vina log", stdout_path.read_bytes(), file_name=f"{docking_result['run_id']}_vina.log"
        )
    if run_metadata.is_file():
        downloads[2].download_button(
            "Download run metadata", run_metadata.read_bytes(), file_name=f"{docking_result['run_id']}.json"
        )


def methods_page() -> None:
    st.markdown('<div class="eyebrow">Transparent by design</div>', unsafe_allow_html=True)
    st.title("Model & methods")
    st.caption("The web app uses the same endpoint definitions and decision logic as the source notebook.")

    section_head("Five endpoints, one decision surface", "Every raw endpoint is converted to a maximize direction only for dominance testing.")
    method_table = pd.DataFrame(
        [
            ["QED", "Maximize", "RDKit QED", "Drug-likeness summary"],
            ["SA", "Minimize", "RDKit SA Score", "Synthetic accessibility proxy"],
            ["logP", f"Target {LOGP_TARGET}", "Crippen MolLogP", "Moderate lipophilicity"],
            ["logS", "Maximize", "ESOL-style equation", "Aqueous solubility estimate"],
            ["Toxicity", "Minimize", "SMARTS + soft penalties", "Teaching proxy only"],
        ],
        columns=["Endpoint", "Goal", "Implementation", "Interpretation"],
    )
    st.dataframe(method_table, hide_index=True, width="stretch")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("### Surrogate")
        st.write(
            "Each molecule is represented by a 2,048-bit Morgan fingerprint (radius 2). A multi-output Random Forest predicts QED, SA, logP, logS, and the toxicity proxy. Tree variance supplies the uncertainty signal."
        )
        metrics = read_csv("surrogate_metrics.csv")
        metrics_long = metrics.melt("endpoint", var_name="metric", value_name="value")
        chart = (
            alt.Chart(metrics_long)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("endpoint:N", title=None),
                y=alt.Y("value:Q", title="Score"),
                color=alt.Color("metric:N", scale=alt.Scale(range=["#1c9b8c", "#ef6a47"]), legend=alt.Legend(title=None)),
                xOffset="metric:N",
                tooltip=["endpoint", "metric", alt.Tooltip("value:Q", format=".3f")],
            )
            .properties(height=280)
            .interactive()
        )
        st.altair_chart(chart, width="stretch")
    with right:
        st.markdown("### Acquisition")
        st.latex(r"a(x) = \alpha\,q(x) + \beta\,u(x) + \gamma\,d(x)")
        st.write(
            "Quality rewards promising predicted objectives, uncertainty explores where the forest disagrees, and fingerprint diversity discourages repeatedly sampling the same chemical region."
        )
        st.markdown(
            "<div class='science-note'><b>Why Pareto?</b> A weighted endpoint score would hide the compromises. The acquisition score decides what to evaluate next; Pareto dominance decides which evaluated candidates remain compelling.</div>",
            unsafe_allow_html=True,
        )

    section_head(
        "Mutation engine",
        "The current generator is an interpretable beam search, not an exhaustive chemical-space enumerator.",
    )
    operator_table = pd.DataFrame(
        [
            ["methyl_add", "Adds CH₃ to every eligible carbon bearing H", "Skips carbonyl carbons; valence checked by RDKit"],
            ["methyl_remove", "Deletes every terminal carbon attached to carbon", "Only degree-1 carbons; not general fragment deletion"],
            ["ring_F", "Replaces each aromatic C–H with F", "Aromatic carbon sites only"],
            ["ring_Cl", "Replaces each aromatic C–H with Cl", "Aromatic carbon sites only"],
            ["ring_OH", "Replaces each aromatic C–H with OH", "Aromatic carbon sites only"],
            ["ring_Me", "Replaces each aromatic C–H with CH₃", "Aromatic carbon sites only"],
        ],
        columns=["Operator", "Enumeration", "Boundary"],
    )
    st.dataframe(operator_table, hide_index=True, width="stretch")
    coverage_a, coverage_b = st.columns(2, gap="large")
    with coverage_a:
        st.markdown("#### What is complete")
        st.write(
            "For each selected parent, every atom site compatible with the six enabled rules is attempted once. "
            "Products are sanitized, canonicalized, deduplicated, scored, and filtered."
        )
    with coverage_b:
        st.markdown("#### Where coverage is pruned")
        st.write(
            "Only the top parent beam continues to the next generation, ranked by QED and logS. "
            "QED/MW filters, duplicate removal, the parent limit, and the 20-generation ceiling all remove branches."
        )
    with st.expander("Mutation operators needed for broader chemical coverage"):
        st.markdown(
            """
            - Heteroatom and halogen substitutions beyond F/Cl; alkyl, alkoxy, amine, amide, sulfonamide, and other attachments.
            - Functional-group transformations, matched molecular-pair rules, and medicinal-chemistry bioisosteres.
            - Bond-order edits, linker insertion/deletion/replacement, and controlled fragment growth or trimming.
            - Ring formation, opening, fusion, contraction, expansion, and scaffold hopping.
            - Reaction-template operators with protected-valence and synthetic-feasibility constraints.
            - Tautomer, protonation, regioisomer, and stereochemistry enumeration.
            - Fragment crossover/recombination and multi-seed exploration.

            These should be introduced as versioned operator families with unit tests, provenance, per-operator budgets, and chemistry-aware applicability rules—not as unrestricted random graph edits.
            """
        )

    section_head("Validation & scope", "Useful for workflow design and teaching; intentionally honest about what has not been validated.")
    scope_a, scope_b, scope_c = st.columns(3)
    with scope_a:
        st.markdown("#### ✓ What is real")
        st.write("RDKit descriptors, chemical sanitization, Morgan fingerprints, trained Random Forests, non-dominated sorting, and a reproducible active loop.")
    with scope_b:
        st.markdown("#### △ What is approximate")
        st.write("ESOL-style logS, tree-variance uncertainty, a small local chemical neighbourhood, and a simplified scalar acquisition policy.")
    with scope_c:
        st.markdown("#### ✕ What it is not")
        st.write("A clinical predictor, regulatory toxicology model, wet-lab substitute, or evidence that a Pareto-front molecule is safe or effective.")

    with st.expander("Research-grade upgrade path"):
        st.markdown(
            """
            1. Replace proxy endpoints with validated assay models or measured data.
            2. Add multiple chemically diverse seeds and reaction-aware operators.
            3. Calibrate uncertainty with Gaussian Processes or deep ensembles.
            4. Replace scalar acquisition with batched qEHVI in BoTorch.
            5. Track full five-dimensional hypervolume and scaffold diversity.
            """
        )


def footer() -> None:
    st.markdown(
        """
        <div class="footer">
          <span>MolParetoBO Studio · local research prototype</span>
          <span>Computational scores are not experimental or clinical evidence.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


load_styles()
current_page = sidebar()
if current_page == "Overview":
    overview_page()
elif current_page == "Design lab":
    design_lab_page()
elif current_page == "Molecule library":
    library_page()
elif current_page == "Docking":
    docking_page()
else:
    methods_page()
footer()
