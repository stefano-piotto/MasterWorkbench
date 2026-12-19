from __future__ import annotations

import io
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from .common import APP_ROOT, MASTER_ROOT, PROJECTS, tool_intro


PARETO_ROOT = MASTER_ROOT / "MolParetoBO-Studio"
DATA_ROOT = PARETO_ROOT / "data"
TEST_SEED = APP_ROOT / "examples" / "pareto" / "ibuprofen_test_seed.csv"
PARETO_MANUAL = APP_ROOT / "docs" / "PARETO_USER_GUIDE.md"

if str(PARETO_ROOT) not in sys.path:
    sys.path.insert(0, str(PARETO_ROOT))

try:
    from molpareto.core import (
        LOGP_TARGET,
        SEED_NAME,
        SEED_SMILES,
        TARGET_COLUMNS,
        build_candidate_pool,
        evaluate_surrogate,
        label_pareto,
        run_active_loop,
        score_smiles,
        validate_seed_frame,
    )
except Exception as exc:  # pragma: no cover - shown as a UI dependency error
    ENGINE_IMPORT_ERROR: Exception | None = exc
else:
    ENGINE_IMPORT_ERROR = None


OPERATORS = {
    "Methyl addition": "methyl_add",
    "Methyl removal": "methyl_remove",
    "Aromatic F": "ring_F",
    "Aromatic Cl": "ring_Cl",
    "Aromatic OH": "ring_OH",
    "Aromatic Me": "ring_Me",
}


@st.cache_data(show_spinner=False)
def load_reference_portfolio(data_root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(data_root)
    return pd.read_csv(root / "pareto_labelled.csv"), pd.read_csv(root / "optimization_history.csv")


# Backwards-compatible public name used by the original MVP tests and any
# external notebooks that imported the preliminary page helper.
def load_pareto_data(data_root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_reference_portfolio(data_root)


def _clear_after_seed() -> None:
    for key in ("pareto_pool", "pareto_surrogate", "pareto_front", "pareto_loop"):
        st.session_state.pop(key, None)


def _clear_after_pool() -> None:
    for key in ("pareto_surrogate", "pareto_front", "pareto_loop"):
        st.session_state.pop(key, None)


def _set_seed(name: str, smiles: str) -> None:
    scored = score_smiles(smiles, name=name)
    st.session_state["pareto_seed_name"] = name
    st.session_state["pareto_seed_smiles"] = str(scored["smiles"])
    st.session_state["pareto_seed_score"] = scored
    _clear_after_seed()


def _navigation() -> str:
    pool: pd.DataFrame | None = st.session_state.get("pareto_pool")
    pool_ready = bool(
        pool is not None
        and not pool.empty
        and "kept" in pool
        and int(pool["kept"].astype(bool).sum()) >= 8
    )
    has_seed = bool(st.session_state.get("pareto_seed_smiles"))
    has_surrogate = st.session_state.get("pareto_surrogate") is not None
    has_front = st.session_state.get("pareto_front") is not None
    has_loop = st.session_state.get("pareto_loop") is not None
    sections = (
        ("Overview", "overview", True, "Notebook workflow and scientific scope"),
        ("Seed & Oracle", "seed", True, "Load and score the starting molecule"),
        ("Mutations", "mutations", has_seed, "Requires a validated seed molecule"),
        ("Surrogate", "surrogate", pool_ready, "Requires at least eight suitable candidates"),
        ("Pareto Front", "front", has_surrogate, "Requires completed surrogate validation"),
        ("Active Loop", "loop", has_front, "Requires a calculated Pareto front"),
        ("Results", "results", has_loop, "Requires a completed active loop"),
        ("User Guide", "guide", True, "Read the complete guide and worked example"),
    )
    availability = {label: enabled for label, _, enabled, _ in sections}
    current = st.session_state.get("pareto_section", "Overview")
    if current not in availability or not availability[current]:
        current = "Overview"
        st.session_state["pareto_section"] = current
    st.caption("The notebook sequence is enforced: grey sections unlock only when the previous calculation is ready.")
    for row_start in range(0, len(sections), 4):
        row = sections[row_start : row_start + 4]
        columns = st.columns(4, gap="small")
        for column, (label, slug, enabled, help_text) in zip(columns, row):
            if column.button(
                label,
                key=f"pareto_nav_{slug}",
                type="primary" if current == label else "secondary",
                disabled=not enabled,
                help=help_text,
                use_container_width=True,
            ):
                st.session_state["pareto_section"] = label
                st.rerun()
    return current


def _render_overview() -> None:
    st.markdown("### Notebook-aligned MolParetoBO workflow")
    st.markdown(
        "This implementation follows the original notebook rather than replacing it with a different optimizer. "
        "The core phase starts from one molecule and uses transparent local mutations and computational oracles."
    )
    steps = (
        ("1", "Seed", "Ibuprofen or a validated SMILES"),
        ("2", "Mutate", "Me add/remove and ring F/Cl/OH/Me"),
        ("3", "Score", "QED, SA, logP, logS and tox proxy"),
        ("4", "Learn", "Morgan fingerprints and multi-output RF"),
        ("5", "Pareto", "Five objectives without one weighted endpoint"),
        ("6", "Acquire", "Quality + uncertainty + diversity"),
    )
    columns = st.columns(3)
    for index, (number, title, body) in enumerate(steps):
        with columns[index % 3]:
            st.markdown(
                f"<div class='workflow-step'><strong>{number}. {title}</strong><span>{body}</span></div>",
                unsafe_allow_html=True,
            )
    if (DATA_ROOT / "pareto_labelled.csv").exists():
        candidates, history = load_reference_portfolio(DATA_ROOT)
        front = candidates.loc[candidates["on_front"].astype(bool)]
        metrics = st.columns(4)
        metrics[0].metric("Bundled evaluated molecules", len(candidates))
        metrics[1].metric("Bundled Pareto front", len(front))
        metrics[2].metric("Notebook loop rounds", len(history))
        metrics[3].metric("Seed", SEED_NAME)
    st.warning(
        "QED, SA, ESOL-style logS and the toxicity proxy are computational teaching endpoints. "
        "A Pareto-front molecule is an undominated compromise, not a validated drug candidate."
    )
    st.markdown("#### Locked notebook decisions")
    st.dataframe(
        pd.DataFrame(
            [
                ["Seed count", "One molecule"],
                ["Default seed", "Ibuprofen"],
                ["Objectives", "QED ↑ · SA ↓ · logP near 2.5 · logS ↑ · tox ↓"],
                ["Fingerprints", "Morgan radius 2 · 2048 bits"],
                ["Surrogate", "Multi-output Random Forest"],
                ["Acquisition", "0.5 quality + 0.3 uncertainty + 0.2 diversity"],
            ],
            columns=["Decision", "Notebook setting"],
        ),
        hide_index=True,
        use_container_width=True,
    )


def _render_seed() -> None:
    st.markdown("### Seed molecule and oracle check")
    st.caption("Notebook sections 3–4 · validate the seed, then calculate the five endpoint values.")
    download_col, use_col = st.columns(2)
    download_col.download_button(
        "Download ready seed CSV",
        TEST_SEED.read_bytes(),
        TEST_SEED.name,
        "text/csv",
        use_container_width=True,
    )
    if use_col.button(
        "Use notebook ibuprofen seed",
        type="primary",
        use_container_width=True,
        key="pareto_use_notebook_seed",
    ):
        frame = validate_seed_frame(pd.read_csv(TEST_SEED))
        _set_seed(str(frame.loc[0, "name"]), str(frame.loc[0, "smiles"]))
        st.rerun()

    upload = st.file_uploader(
        "Upload a seed CSV",
        type=["csv"],
        help="Required columns: name, smiles. The core notebook uses one seed, but the file may contain alternatives.",
        key="pareto_seed_upload",
    )
    if upload is not None:
        try:
            uploaded_seeds = validate_seed_frame(pd.read_csv(io.BytesIO(upload.getvalue())))
        except Exception as exc:
            st.error(f"Seed file not accepted: {exc}")
        else:
            labels = [f"{row.name} · {row.smiles}" for row in uploaded_seeds.itertuples()]
            selected = st.selectbox("Seed molecule", range(len(labels)), format_func=labels.__getitem__)
            if st.button("Use selected seed", type="primary", key="pareto_use_selected_seed"):
                row = uploaded_seeds.iloc[int(selected)]
                _set_seed(str(row["name"]), str(row["smiles"]))
                st.rerun()

    with st.expander("Enter one seed manually"):
        with st.form("pareto_manual_seed"):
            name = st.text_input("Seed name", value="Ibuprofen")
            smiles = st.text_input("Seed SMILES", value=SEED_SMILES)
            submitted = st.form_submit_button("Validate and use seed")
        if submitted:
            try:
                _set_seed(name.strip(), smiles.strip())
            except Exception as exc:
                st.error(str(exc))
            else:
                st.rerun()

    score = st.session_state.get("pareto_seed_score")
    if score is not None:
        st.success(
            f"Seed ready: {st.session_state['pareto_seed_name']} · "
            f"canonical SMILES `{st.session_state['pareto_seed_smiles']}`"
        )
        values = st.columns(6)
        values[0].metric("QED ↑", f"{float(score['qed']):.3f}")
        values[1].metric("SA ↓", f"{float(score['sa']):.3f}")
        values[2].metric(f"logP → {LOGP_TARGET}", f"{float(score['logp']):.3f}")
        values[3].metric("logS ↑", f"{float(score['logs']):.3f}")
        values[4].metric("Tox proxy ↓", f"{float(score['tox']):.3f}")
        values[5].metric("MW", f"{float(score['mw']):.1f}")
        st.info("Seed validation completed. The Mutations section is now available.")


def _render_mutations() -> None:
    st.markdown("### Molecular mutations and suitability filters")
    st.caption("Notebook section 5 · generate a local, interpretable chemical neighbourhood and score every molecule.")
    st.code(st.session_state["pareto_seed_smiles"], language=None)
    first, second, third = st.columns(3)
    generations = first.number_input("Generations", 1, 5, 2, 1)
    max_parents = second.number_input("Maximum parents per generation", 1, 12, 6, 1)
    qed_min = third.number_input("Minimum QED", 0.0, 0.9, 0.3, 0.05)
    mw_left, mw_right = st.columns(2)
    mw_min = mw_left.number_input("Minimum molecular weight", 50.0, 600.0, 150.0, 10.0)
    mw_max = mw_right.number_input("Maximum molecular weight", 60.0, 900.0, 450.0, 10.0)
    selected_labels = st.multiselect(
        "Mutation operators",
        list(OPERATORS),
        default=list(OPERATORS),
    )
    operators = [OPERATORS[label] for label in selected_labels]
    disabled = not operators or mw_min >= mw_max
    if st.button(
        "Generate and score candidate pool",
        type="primary",
        disabled=disabled,
        key="pareto_generate_pool",
    ):
        try:
            with st.spinner("Generating analogues and evaluating the notebook oracles…"):
                pool = build_candidate_pool(
                    st.session_state["pareto_seed_smiles"],
                    generations=int(generations),
                    max_parents=int(max_parents),
                    qed_min=float(qed_min),
                    mw_min=float(mw_min),
                    mw_max=float(mw_max),
                    operators=operators,
                )
        except Exception as exc:
            st.error(f"Candidate generation failed: {exc}")
        else:
            st.session_state["pareto_pool"] = pool
            st.session_state["pareto_pool_config"] = {
                "generations": int(generations),
                "max_parents": int(max_parents),
                "qed_min": float(qed_min),
                "mw_min": float(mw_min),
                "mw_max": float(mw_max),
                "operators": operators,
            }
            _clear_after_pool()
            st.session_state["pareto_flash"] = f"Generated {len(pool)} unique molecules."
            st.rerun()

    pool: pd.DataFrame | None = st.session_state.get("pareto_pool")
    if pool is None:
        st.info("Generate the pool to unlock surrogate validation.")
        return
    flash = st.session_state.pop("pareto_flash", None)
    if flash:
        st.success(flash)
    kept = pool.loc[pool["kept"].astype(bool)]
    metrics = st.columns(4)
    metrics[0].metric("Unique molecules", len(pool))
    metrics[1].metric("Suitable molecules", len(kept))
    metrics[2].metric("Rejected by filters", len(pool) - len(kept))
    metrics[3].metric("Maximum generation", int(pool["generation"].max()))
    if len(kept) < 8:
        st.warning("Fewer than eight molecules passed. Relax filters or enable more operators.")
    else:
        st.info("Candidate pool ready. Surrogate validation is now available.")
    shown = ["generation", "parent", "mutation", "smiles", "kept", "qed", "sa", "logp", "logs", "tox", "mw"]
    st.dataframe(pool[shown], hide_index=True, use_container_width=True)
    st.download_button(
        "Download scored candidate pool",
        pool[shown].to_csv(index=False),
        "molpareto_candidate_pool.csv",
        "text/csv",
    )


def _render_surrogate() -> None:
    st.markdown("### Morgan-fingerprint Random Forest surrogate")
    st.caption("Notebook section 6 · 2048-bit Morgan fingerprints, five RF outputs and a fixed holdout check.")
    pool: pd.DataFrame = st.session_state["pareto_pool"]
    if st.button("Run surrogate holdout validation", type="primary", key="pareto_run_surrogate"):
        try:
            with st.spinner("Fitting the five-output surrogate and scoring the holdout…"):
                evaluation = evaluate_surrogate(pool, random_state=42)
        except Exception as exc:
            st.error(f"Surrogate validation failed: {exc}")
        else:
            st.session_state["pareto_surrogate"] = {
                "metrics": evaluation["metrics"],
                "predictions": evaluation["predictions"],
                "train_size": len(evaluation["train"]),
                "test_size": len(evaluation["test"]),
            }
            st.session_state.pop("pareto_front", None)
            st.session_state.pop("pareto_loop", None)
            st.rerun()
    evaluation = st.session_state.get("pareto_surrogate")
    if evaluation is None:
        st.info("Run the holdout validation to unlock the Pareto Front section.")
        return
    st.success(
        f"Surrogate ready: {evaluation['train_size']} training molecules and "
        f"{evaluation['test_size']} holdout molecules."
    )
    st.dataframe(evaluation["metrics"], hide_index=True, use_container_width=True)
    predictions = evaluation["predictions"]
    chart = (
        alt.Chart(predictions)
        .mark_circle(size=95, opacity=0.8, color="#ed7d31")
        .encode(
            x=alt.X("observed_qed:Q", title="Observed QED", scale=alt.Scale(zero=False)),
            y=alt.Y("predicted_qed:Q", title="Predicted QED", scale=alt.Scale(zero=False)),
            tooltip=["mutation:N", "smiles:N", alt.Tooltip("observed_qed:Q", format=".3f"), alt.Tooltip("predicted_qed:Q", format=".3f")],
        )
        .properties(height=330)
        .interactive()
    )
    st.altair_chart(chart, use_container_width=True)
    st.dataframe(predictions, hide_index=True, use_container_width=True)
    st.warning("Tree-ensemble dispersion is an empirical uncertainty signal, not a calibrated posterior.")


def _render_front() -> None:
    st.markdown("### Five-objective Pareto front")
    st.caption("Notebook section 7 · QED ↑, SA ↓, logP near 2.5, logS ↑ and tox proxy ↓.")
    pool: pd.DataFrame = st.session_state["pareto_pool"]
    if st.button("Calculate Pareto front", type="primary", key="pareto_calculate_front"):
        kept = pool.loc[pool["kept"].astype(bool)].reset_index(drop=True)
        st.session_state["pareto_front"] = label_pareto(kept)
        st.session_state.pop("pareto_loop", None)
        st.rerun()
    front_frame: pd.DataFrame | None = st.session_state.get("pareto_front")
    if front_frame is None:
        st.info("Calculate the front to unlock the Active Loop section.")
        return
    front = front_frame.loc[front_frame["on_front"].astype(bool)]
    metrics = st.columns(3)
    metrics[0].metric("Suitable molecules", len(front_frame))
    metrics[1].metric("Non-dominated molecules", len(front))
    metrics[2].metric("Front fraction", f"{100 * len(front) / max(1, len(front_frame)):.1f}%")
    axes = ["qed", "sa", "logp", "logs", "tox", "mw"]
    x_col, y_col = st.columns(2)
    x_axis = x_col.selectbox("Horizontal axis", axes, index=0)
    y_axis = y_col.selectbox("Vertical axis", axes, index=1)
    chart_frame = front_frame.copy()
    chart_frame["Portfolio"] = np.where(chart_frame["on_front"], "Pareto front", "Candidate")
    y_scale = alt.Scale(zero=False, reverse=y_axis in {"sa", "tox"})
    chart = (
        alt.Chart(chart_frame)
        .mark_circle(size=90, opacity=0.82)
        .encode(
            x=alt.X(f"{x_axis}:Q", title=x_axis, scale=alt.Scale(zero=False)),
            y=alt.Y(f"{y_axis}:Q", title=y_axis, scale=y_scale),
            color=alt.Color(
                "Portfolio:N",
                scale=alt.Scale(domain=["Pareto front", "Candidate"], range=["#ed7d31", "#0284c7"]),
            ),
            tooltip=["mutation:N", "smiles:N", "qed:Q", "sa:Q", "logp:Q", "logs:Q", "tox:Q"],
        )
        .properties(height=420)
        .interactive()
    )
    st.altair_chart(chart, use_container_width=True)
    st.dataframe(
        front[["mutation", "smiles", "qed", "sa", "logp", "logs", "tox", "mw"]],
        hide_index=True,
        use_container_width=True,
    )
    st.download_button(
        "Download Pareto front",
        front.to_csv(index=False),
        "molpareto_front.csv",
        "text/csv",
    )


def _render_loop() -> None:
    st.markdown("### Surrogate-assisted active loop")
    st.caption("Notebook section 8 · rank by predicted quality, uncertainty and Tanimoto diversity, then reveal oracle labels.")
    pool: pd.DataFrame = st.session_state["pareto_pool"]
    eligible_count = int(pool["kept"].astype(bool).sum())
    sizes = st.columns(3)
    initial_size = sizes[0].number_input(
        "Initial labelled molecules",
        min_value=4,
        max_value=max(4, eligible_count - 1),
        value=min(12, max(4, eligible_count - 1)),
        step=1,
    )
    iterations = sizes[1].number_input("Iterations", min_value=1, max_value=10, value=4, step=1)
    batch_size = sizes[2].number_input("Batch size", min_value=1, max_value=8, value=4, step=1)
    weights = st.columns(3)
    alpha = weights[0].number_input("Quality weight α", 0.0, 1.0, 0.5, 0.1)
    beta = weights[1].number_input("Uncertainty weight β", 0.0, 1.0, 0.3, 0.1)
    gamma = weights[2].number_input("Diversity weight γ", 0.0, 1.0, 0.2, 0.1)
    total = float(alpha + beta + gamma)
    if total > 0:
        normalized = (alpha / total, beta / total, gamma / total)
        st.caption(
            f"Normalized acquisition weights: α={normalized[0]:.2f}, β={normalized[1]:.2f}, γ={normalized[2]:.2f}."
        )
    if st.button(
        "Run active optimization loop",
        type="primary",
        disabled=total <= 0,
        key="pareto_run_loop",
    ):
        try:
            with st.spinner("Refitting the surrogate, selecting batches and updating the Pareto front…"):
                result = run_active_loop(
                    pool,
                    initial_size=int(initial_size),
                    iterations=int(iterations),
                    batch_size=int(batch_size),
                    alpha=normalized[0],
                    beta=normalized[1],
                    gamma=normalized[2],
                    random_state=42,
                )
        except Exception as exc:
            st.error(f"Active loop failed: {exc}")
        else:
            st.session_state["pareto_loop"] = result
            st.session_state["pareto_section"] = "Results"
            st.rerun()


def _render_results() -> None:
    st.markdown("### Optimization results")
    result: dict[str, pd.DataFrame] = st.session_state["pareto_loop"]
    history = result["history"]
    labelled = result["labelled"]
    front = labelled.loc[labelled["on_front"].astype(bool)]
    selections = result["selections"]
    metrics = st.columns(4)
    metrics[0].metric("Evaluated molecules", len(labelled))
    metrics[1].metric("Final Pareto front", len(front))
    metrics[2].metric("Acquired molecules", len(selections))
    metrics[3].metric("Final 2D hypervolume", f"{float(history['hypervolume'].iloc[-1]):.3f}")
    chart_data = history.set_index("iteration")[["front_size", "hypervolume"]]
    st.line_chart(chart_data)
    st.markdown("#### Loop history")
    st.dataframe(history, hide_index=True, use_container_width=True)
    st.markdown("#### Final five-objective front")
    st.dataframe(
        front[["mutation", "smiles", "qed", "sa", "logp", "logs", "tox", "mw"]],
        hide_index=True,
        use_container_width=True,
    )
    st.markdown("#### Acquired batches")
    if selections.empty:
        st.info("No candidates were acquired because the pool was exhausted by the initial design.")
    else:
        shown = [
            "selected_iteration",
            "mutation",
            "smiles",
            "acquisition",
            "acq_quality",
            "acq_uncertainty",
            "acq_diversity",
        ]
        st.dataframe(selections[shown], hide_index=True, use_container_width=True)
    downloads = st.columns(3)
    downloads[0].download_button("Download history", history.to_csv(index=False), "molpareto_history.csv", "text/csv")
    downloads[1].download_button("Download final front", front.to_csv(index=False), "molpareto_final_front.csv", "text/csv")
    downloads[2].download_button("Download selections", selections.to_csv(index=False), "molpareto_selections.csv", "text/csv")
    st.warning(
        "These results reproduce a computational notebook workflow. They require chemistry review and experimental validation."
    )
    if st.button("Start a new Pareto session", key="pareto_start_new_session"):
        for key in (
            "pareto_seed_name",
            "pareto_seed_smiles",
            "pareto_seed_score",
            "pareto_pool",
            "pareto_pool_config",
            "pareto_surrogate",
            "pareto_front",
            "pareto_loop",
        ):
            st.session_state.pop(key, None)
        st.session_state["pareto_section"] = "Seed & Oracle"
        st.rerun()


def _render_manual() -> None:
    manual = PARETO_MANUAL.read_text(encoding="utf-8")
    marker = "<!-- READY_SEED_DOWNLOAD -->"
    before, after = manual.split(marker, maxsplit=1)
    st.markdown(before)
    st.download_button(
        "Download ready Ibuprofen seed CSV",
        TEST_SEED.read_bytes(),
        TEST_SEED.name,
        "text/csv",
        key="pareto_guide_seed_download",
    )
    st.markdown(after)


def render_pareto() -> None:
    tool_intro(PROJECTS[1], "Multi-objective molecular optimization")
    if ENGINE_IMPORT_ERROR is not None:
        st.error(f"The MolParetoBO engine could not be loaded: {ENGINE_IMPORT_ERROR}")
        st.code(str(PARETO_ROOT), language=None)
        return
    section = _navigation()
    st.divider()
    if section == "Overview":
        _render_overview()
    elif section == "Seed & Oracle":
        _render_seed()
    elif section == "Mutations":
        _render_mutations()
    elif section == "Surrogate":
        _render_surrogate()
    elif section == "Pareto Front":
        _render_front()
    elif section == "Active Loop":
        _render_loop()
    elif section == "Results":
        _render_results()
    else:
        _render_manual()
