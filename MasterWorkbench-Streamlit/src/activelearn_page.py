from __future__ import annotations

import io
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from activelearn_ed.benchmark import BenchmarkResult, run_quick_benchmark
from activelearn_ed.campaign import CampaignService
from activelearn_ed.features import validate_generic_frame
from activelearn_ed.persistence import export_campaign_zip, import_campaign_zip
from activelearn_ed.schemas import (
    AcquisitionWeights,
    CampaignMode,
    EnsembleConfig,
    GenericSchema,
    Objective,
)

from .common import APP_ROOT, MASTER_ROOT, PROJECTS, tool_intro


NOTEBOOK_PATH = MASTER_ROOT / "ActiveLearn-MD" / "notebooks" / "ActiveLearn_MD_Block1.ipynb"
RUNTIME_ROOT = APP_ROOT / "runtime"
CAMPAIGN_DATABASE = RUNTIME_ROOT / "activelearn_ed.sqlite"
CAMPAIGN_STORAGE = RUNTIME_ROOT / "campaigns"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
EXAMPLES_ROOT = APP_ROOT / "examples" / "activelearn"
QUICK_MANUAL = APP_ROOT / "docs" / "ACTIVELEARN_QUICK_START.md"

MOLECULE_BENCHMARK_SCHEMA = GenericSchema(
    id_column="object_id",
    endpoint_column="pKi",
    numeric_features=("MW", "cLogP", "TPSA", "HBD", "HBA", "RotBonds"),
    categorical_features=(),
    objective=Objective.MAXIMIZE,
    endpoint_unit="pKi",
    group_column="scaffold_group",
)

FORMULATION_BENCHMARK_SCHEMA = GenericSchema(
    id_column="formulation_id",
    endpoint_column="EE",
    numeric_features=(
        "polymer_MW",
        "LA_GA",
        "mol_MW",
        "mol_logP",
        "mol_TPSA",
        "mol_melting_point",
        "mol_Hacceptors",
        "mol_Hdonors",
        "drug_polymer_ratio",
        "surfactant_concentration",
        "aqueous_organic_ratio",
        "pH",
    ),
    categorical_features=("polymer_type", "surfactant_type", "solvent_type", "process_type"),
    objective=Objective.MAXIMIZE,
    endpoint_unit="%",
    group_column="drug_group",
)


@st.cache_data(show_spinner=False)
def load_notebook_summary(path: str | Path) -> dict:
    notebook_path = Path(path)
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]
    markdown_cells = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "markdown"]
    source = "\n".join("".join(cell.get("source", [])) for cell in code_cells)

    def integer(name: str) -> int | None:
        match = re.search(rf'["\']{re.escape(name)}["\']\s*:\s*(\d+)', source)
        return int(match.group(1)) if match else None

    weights = {}
    for name in ("uncertainty", "diversity", "predicted_value", "domain_safety", "cost_efficiency"):
        match = re.search(rf'["\']{name}["\']\s*:\s*([0-9.]+)', source)
        if match:
            weights[name] = float(match.group(1))
    return {
        "cells": len(notebook.get("cells", [])),
        "code_cells": len(code_cells),
        "markdown_cells": len(markdown_cells),
        "kernel": notebook.get("metadata", {}).get("kernelspec", {}).get("display_name", "unknown"),
        "n_estimators": integer("n_estimators"),
        "ensemble_models": integer("n_ensemble_models"),
        "batch_size": integer("batch_size"),
        "weights": weights,
    }


@st.cache_data(show_spinner=False)
def _read_table(name: str, payload: bytes) -> pd.DataFrame:
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValueError("The file exceeds the ActiveLearn-ED 50 MB limit.")
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(io.BytesIO(payload))
    elif suffix == ".xlsx":
        frame = pd.read_excel(io.BytesIO(payload), engine="openpyxl")
    else:
        raise ValueError("Unsupported format: use CSV or XLSX.")
    frame.columns = [str(column) for column in frame.columns]
    return frame


def _service() -> CampaignService:
    return CampaignService(CAMPAIGN_DATABASE, CAMPAIGN_STORAGE)


def _guess_column(columns: list[str], names: tuple[str, ...], fallback: int = 0) -> str:
    lower = {column.lower(): column for column in columns}
    for name in names:
        if name in lower:
            return lower[name]
    return columns[min(fallback, len(columns) - 1)]


def _mapping_editor(frame: pd.DataFrame) -> GenericSchema | None:
    columns = list(frame.columns)
    if len(columns) < 3:
        st.error("At least three columns are required: ID, endpoint, and one feature.")
        return None
    left, middle, right = st.columns(3)
    id_default = _guess_column(columns, ("id", "object_id", "molecule_id", "formulation_id"))
    with left:
        id_column = st.selectbox("Unique ID column", columns, index=columns.index(id_default))
    endpoint_options = [column for column in columns if column != id_column]
    endpoint_default = _guess_column(endpoint_options, ("endpoint", "target", "y", "ee", "pki"))
    with middle:
        endpoint_column = st.selectbox(
            "Endpoint (blank for candidates)",
            endpoint_options,
            index=endpoint_options.index(endpoint_default),
        )
    with right:
        objective_label = st.selectbox("Objective", ["Maximize", "Minimize"])
    excluded = {id_column, endpoint_column}
    feature_options = [column for column in columns if column not in excluded]
    numeric_defaults = [
        column for column in feature_options if pd.api.types.is_numeric_dtype(frame[column])
    ]
    numeric_features = st.multiselect(
        "Numeric pre-experiment features",
        feature_options,
        default=numeric_defaults,
        help="Do not include the endpoint, the ID, or outcomes known only after the experiment.",
    )
    categorical_options = [column for column in feature_options if column not in numeric_features]
    categorical_features = st.multiselect(
        "Categorical pre-experiment features",
        categorical_options,
        default=[],
    )
    group_options = ["— no group —"] + [
        column
        for column in columns
        if column not in {id_column, endpoint_column, *numeric_features, *categorical_features}
    ]
    group_column = st.selectbox(
        "Retrospective split group (optional)",
        group_options,
        help="Examples: scaffold, drug identity, or study. The group is not a model feature.",
    )
    endpoint_unit = st.text_input("Endpoint unit", value="", placeholder="e.g. %, pKi, mg/L")
    try:
        return GenericSchema(
            id_column=id_column,
            endpoint_column=endpoint_column,
            numeric_features=tuple(numeric_features),
            categorical_features=tuple(categorical_features),
            objective=Objective.MAXIMIZE if objective_label == "Maximize" else Objective.MINIMIZE,
            endpoint_unit=endpoint_unit.strip(),
            group_column=None if group_column.startswith("—") else group_column,
        )
    except ValueError as exc:
        st.warning(str(exc))
        return None


def _current_input() -> tuple[pd.DataFrame | None, GenericSchema | None]:
    return st.session_state.get("activelearn_frame"), st.session_state.get("activelearn_schema")


def _example_bytes(filename: str) -> bytes:
    return (EXAMPLES_ROOT / filename).read_bytes()


def _activate_benchmark_example(filename: str, schema: GenericSchema, label: str) -> None:
    st.session_state["activelearn_frame"] = pd.read_csv(EXAMPLES_ROOT / filename)
    st.session_state["activelearn_schema"] = schema
    st.session_state["activelearn_source_name"] = label
    st.session_state.pop("activelearn_benchmark", None)
    st.session_state["activelearn_section"] = "Benchmark"


def _created_label(value: str) -> str:
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(value)[:16].replace("T", " ")


def _render_example_downloads(key_prefix: str) -> None:
    campaign_a, campaign_b = st.columns(2)
    campaign_a.download_button(
        "Download molecules campaign · 20 + 26",
        _example_bytes("molecules_campaign_example.csv"),
        "molecules_campaign_example.csv",
        "text/csv",
        key=f"{key_prefix}_molecules_campaign",
        use_container_width=True,
    )
    campaign_b.download_button(
        "Download formulations campaign · 20 + 15",
        _example_bytes("formulations_campaign_example.csv"),
        "formulations_campaign_example.csv",
        "text/csv",
        key=f"{key_prefix}_formulations_campaign",
        use_container_width=True,
    )
    benchmark_a, benchmark_b = st.columns(2)
    benchmark_a.download_button(
        "Download molecules benchmark · 46",
        _example_bytes("molecules_benchmark_example.csv"),
        "molecules_benchmark_example.csv",
        "text/csv",
        key=f"{key_prefix}_molecules_benchmark",
        use_container_width=True,
    )
    benchmark_b.download_button(
        "Download formulations benchmark · 60",
        _example_bytes("formulations_benchmark_example.csv"),
        "formulations_benchmark_example.csv",
        "text/csv",
        key=f"{key_prefix}_formulations_benchmark",
        use_container_width=True,
    )


def _render_manual() -> None:
    manual = QUICK_MANUAL.read_text(encoding="utf-8")
    marker = "<!-- EXAMPLE_DOWNLOADS -->"
    before, after = manual.split(marker, maxsplit=1)
    st.markdown(before)
    _render_example_downloads("guide")
    st.markdown(after)


def _render_archive_restore(key_suffix: str) -> None:
    with st.expander("Restore a saved campaign archive"):
        archive_revision = st.session_state.get("activelearn_archive_revision", 0)
        archive = st.file_uploader(
            "ActiveLearn-ED ZIP archive",
            type=["zip"],
            key=f"activelearn_archive_upload_{key_suffix}_{archive_revision}",
        )
        if archive is not None and st.button("Import archive", key=f"import_archive_{key_suffix}"):
            try:
                restored_uuid = import_campaign_zip(
                    CAMPAIGN_DATABASE,
                    CAMPAIGN_STORAGE,
                    archive.getvalue(),
                )
            except Exception as exc:
                st.error(f"Archive not imported: {exc}")
            else:
                st.session_state["activelearn_selected_campaign"] = restored_uuid
                st.session_state["activelearn_campaign_picker"] = restored_uuid
                st.session_state["activelearn_section"] = "Campaigns"
                st.session_state["activelearn_archive_revision"] = archive_revision + 1
                st.session_state["activelearn_flash"] = f"Campaign {restored_uuid} restored from archive."
                st.rerun()


def _render_overview() -> None:
    st.markdown("### From data to the next measurement")
    columns = st.columns(5)
    steps = (
        ("1", "Data", "Known measurements and unmeasured pool"),
        ("2", "Model", "10 forests × 100 trees"),
        ("3", "Proposal", "Greedy batch without hidden labels"),
        ("4", "Measure", "Import experimental results"),
        ("5", "Update", "New model and append-only audit"),
    )
    for column, (number, title, body) in zip(columns, steps):
        with column:
            st.markdown(
                f"<div class='workflow-step'><strong>{number}. {title}</strong><span>{body}</span></div>",
                unsafe_allow_html=True,
            )
    u_col, d_col, p_col = st.columns(3)
    with u_col:
        st.info("**U · uncertainty**\n\nSample dispersion of predictions from the 10 independent forests.")
    with d_col:
        st.info("**D · diversity**\n\nMinimum distance from measured objects and objects already reserved in the same batch.")
    with p_col:
        st.info("**P · predicted utility**\n\nPredicted response oriented for maximization or minimization.")
    st.warning(
        "The displayed uncertainty is empirical model dispersion, not a calibrated confidence interval. "
        "It does not represent feasibility, safety, or clinical quality."
    )
    st.markdown("### Choose the workflow")
    campaign_col, benchmark_col = st.columns(2)
    with campaign_col:
        with st.container(border=True):
            st.markdown("#### Prospective campaign")
            st.markdown(
                "Use a **campaign** CSV containing measured rows and candidates with a blank endpoint. "
                "Open **Data & Quality**, map the columns, create the campaign, then use **Campaigns** "
                "to propose, book, and record new measurements."
            )
    with benchmark_col:
        with st.container(border=True):
            st.markdown("#### Retrospective benchmark")
            st.markdown(
                "Use a **benchmark** CSV in which every endpoint is already known. Open **Benchmark**, "
                "load a ready example, and run the comparison. The app hides labels from the learner "
                "while retaining a separate test set for evaluation."
            )
    st.markdown("#### Implementation status")
    st.markdown(
        "- **Operational:** generic CSV/XLSX, ensemble, Gower distance, greedy acquisition, quick benchmark, "
        "persistent campaigns, audit, and ZIP export/import.\n"
        "- **Implemented and under integration:** real PLGA V2 validation, ChEMBL snapshot curation, "
        "Murcko/Tanimoto support, and repeated paired benchmarks.\n"
        "- Synthetic examples verify the software only; they are not scientific results."
    )


def _render_data_quality(service: CampaignService) -> None:
    st.markdown("### Data & Quality")
    st.info("Read the complete **Quick Start Guide** directly in the last ActiveLearn tab.")
    st.caption("The examples are synthetic workflow demonstrations, not scientific results.")
    _render_example_downloads("data_quality")
    st.markdown("#### Start a ready retrospective benchmark")
    st.caption("These actions load both the complete dataset and the correct mapping, then open Benchmark.")
    ready_a, ready_b = st.columns(2)
    if ready_a.button(
        "Use molecular benchmark",
        key="data_load_molecular_benchmark",
        use_container_width=True,
    ):
        _activate_benchmark_example(
            "molecules_benchmark_example.csv",
            MOLECULE_BENCHMARK_SCHEMA,
            "Molecular benchmark example",
        )
        st.rerun()
    if ready_b.button(
        "Use formulation benchmark",
        key="data_load_formulation_benchmark",
        use_container_width=True,
    ):
        _activate_benchmark_example(
            "formulations_benchmark_example.csv",
            FORMULATION_BENCHMARK_SCHEMA,
            "Formulation benchmark example",
        )
        st.rerun()
    _render_archive_restore("data")
    st.markdown("#### Upload and validate your own dataset")
    upload_revision = st.session_state.get("activelearn_upload_revision", 0)
    upload = st.file_uploader(
        "Upload a generic dataset",
        type=["csv", "xlsx"],
        key=f"activelearn_generic_upload_{upload_revision}",
        help="Maximum 50 MB. Measured rows contain an endpoint; candidates leave it blank.",
    )
    if upload is None:
        st.caption("Upload a file to configure the mapping and create a campaign.")
        return
    if st.button("Clear uploaded file", help="Remove the current unsaved upload and mapping from this session."):
        st.session_state.pop("activelearn_frame", None)
        st.session_state.pop("activelearn_schema", None)
        st.session_state.pop("activelearn_source_name", None)
        st.session_state["activelearn_upload_revision"] = upload_revision + 1
        st.rerun()
    try:
        frame = _read_table(upload.name, upload.getvalue())
    except Exception as exc:
        st.error(f"The file could not be read: {exc}")
        return
    st.session_state["activelearn_frame"] = frame
    st.session_state["activelearn_source_name"] = upload.name
    schema = _mapping_editor(frame)
    st.session_state["activelearn_schema"] = schema
    if schema is None:
        return
    errors = validate_generic_frame(frame, schema)
    endpoint = pd.to_numeric(frame[schema.endpoint_column], errors="coerce")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Rows", f"{len(frame):,}")
    metric_columns[1].metric("Measured", f"{int(np.isfinite(endpoint).sum()):,}")
    metric_columns[2].metric("Candidates", f"{int((~np.isfinite(endpoint)).sum()):,}")
    metric_columns[3].metric("Features", len(schema.feature_columns))
    if errors:
        for error in errors:
            st.error(error)
    else:
        st.success("Valid schema: unique IDs and checked numeric values.")
    st.dataframe(frame.head(200), use_container_width=True, hide_index=True)
    st.download_button(
        "Download preview (up to 200 rows)",
        frame.head(200).to_csv(index=False).encode("utf-8"),
        "activelearn_preview.csv",
        "text/csv",
        help="Downloads only the rows shown in the preview table; it does not change the campaign.",
    )

    st.markdown("#### Save this dataset as a campaign")
    st.caption(
        "A saved campaign survives browser and application restarts. Its dataset is copied into a dedicated "
        "folder under `runtime/campaigns`."
    )
    default_name = f"{Path(upload.name).stem} · {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M')}"
    missing_endpoints = int((~np.isfinite(endpoint)).sum())
    mode_options = (
        ["Prospective campaign"]
        if missing_endpoints
        else ["Retrospective demonstration", "Retrospective benchmark"]
    )
    with st.form("activelearn_create_campaign"):
        name = st.text_input(
            "Campaign name",
            value=default_name,
            help="Use a short project name that will remain recognizable in the saved-campaign list.",
        )
        mode_label = st.selectbox(
            "Mode",
            mode_options,
        )
        w1, w2, w3 = st.columns(3)
        uncertainty = w1.number_input("U weight", 0.0, 1.0, 0.4, 0.05)
        diversity = w2.number_input("D weight", 0.0, 1.0, 0.4, 0.05)
        predicted = w3.number_input("P weight", 0.0, 1.0, 0.2, 0.05)
        submitted = st.form_submit_button(
            "Create campaign",
            type="primary",
            disabled=bool(errors) or not name.strip(),
        )
    if submitted:
        modes = {
            "Prospective campaign": CampaignMode.PROSPECTIVE,
            "Retrospective demonstration": CampaignMode.RETROSPECTIVE_DEMO,
            "Retrospective benchmark": CampaignMode.RETROSPECTIVE_BENCHMARK,
        }
        try:
            campaign_uuid = service.create(
                frame,
                schema,
                name,
                AcquisitionWeights(uncertainty, diversity, predicted),
                mode=modes[mode_label],
                ensemble=EnsembleConfig(),
            )
        except Exception as exc:
            st.error(f"Campaign not created: {exc}")
        else:
            st.session_state["activelearn_selected_campaign"] = campaign_uuid
            st.session_state["activelearn_campaign_picker"] = campaign_uuid
            st.session_state["activelearn_section"] = "Campaigns"
            st.session_state["activelearn_flash"] = (
                f"Campaign saved with UUID {campaign_uuid}. The new campaign is selected below."
            )
            st.rerun()


def _render_benchmark() -> None:
    st.markdown("### Quick Benchmark")
    st.warning(
        "**One-seed preview, not a publication result.** The five policies share the split, initial set, "
        "pool, budget, preprocessing, and model settings. The independent test set is never acquirable."
    )
    st.markdown(
        "A benchmark is a **retrospective simulation**: every endpoint is known to the evaluator, but most "
        "labels are hidden from the learning policies. At each step, the simulator reveals only the labels "
        "selected by a policy. A separate holdout set **H** is never available for acquisition and is used "
        "only to calculate MAE, RMSE, and R²."
    )
    st.markdown("#### Start in three steps")
    st.markdown(
        "1. Load one of the ready benchmark datasets below, or upload a fully measured dataset in "
        "**Data & Quality**.\n"
        "2. Keep the default settings for the first run.\n"
        "3. Click **Run quick comparison**, then inspect **Results & Figures**."
    )

    molecule_col, formulation_col = st.columns(2)
    with molecule_col:
        with st.container(border=True):
            st.markdown("**Molecular benchmark** · 46 measured molecules")
            st.download_button(
                "Download molecular benchmark CSV",
                _example_bytes("molecules_benchmark_example.csv"),
                "molecules_benchmark_example.csv",
                "text/csv",
                key="benchmark_download_molecules",
                use_container_width=True,
            )
            if st.button(
                "Load molecular benchmark example",
                key="benchmark_load_molecules",
                use_container_width=True,
            ):
                _activate_benchmark_example(
                    "molecules_benchmark_example.csv",
                    MOLECULE_BENCHMARK_SCHEMA,
                    "Molecular benchmark example",
                )
    with formulation_col:
        with st.container(border=True):
            st.markdown("**Formulation benchmark** · 60 measured formulations")
            st.download_button(
                "Download formulation benchmark CSV",
                _example_bytes("formulations_benchmark_example.csv"),
                "formulations_benchmark_example.csv",
                "text/csv",
                key="benchmark_download_formulations",
                use_container_width=True,
            )
            if st.button(
                "Load formulation benchmark example",
                key="benchmark_load_formulations",
                use_container_width=True,
            ):
                _activate_benchmark_example(
                    "formulations_benchmark_example.csv",
                    FORMULATION_BENCHMARK_SCHEMA,
                    "Formulation benchmark example",
                )

    frame, schema = _current_input()
    if frame is None or schema is None:
        st.info("No dataset is loaded. Select one of the two ready examples above to continue.")
        return
    endpoint = pd.to_numeric(frame[schema.endpoint_column], errors="coerce")
    if not np.isfinite(endpoint).all():
        missing = int((~np.isfinite(endpoint)).sum())
        st.error(
            f"This dataset contains {missing} rows without a finite endpoint. It is suitable for a campaign, "
            "but not for a retrospective benchmark. Load a benchmark example above or upload a fully "
            "measured `*_benchmark_example.csv` file in Data & Quality."
        )
        return
    source_name = st.session_state.get("activelearn_source_name", "Uploaded fully measured dataset")
    st.success(
        f"Ready: {source_name} · {len(frame)} rows · endpoint `{schema.endpoint_column}` · "
        f"group `{schema.group_column or 'none'}`."
    )
    c1, c2, c3, c4 = st.columns(4)
    seed = c1.number_input("Seed", min_value=0, value=42, step=1)
    initial_size = c2.number_input("Initial observations", min_value=4, value=20, step=1)
    new_budget = c3.number_input("New labels", min_value=5, value=15, step=5)
    batch_size = c4.number_input("Batch size", min_value=1, value=5, step=1)
    if st.button("Run quick comparison", type="primary", key="benchmark_run"):
        try:
            with st.spinner("Training models and selecting batches…"):
                result = run_quick_benchmark(
                    frame,
                    schema,
                    seed=int(seed),
                    initial_size=int(initial_size),
                    max_new_labels=int(new_budget),
                    batch_size=int(batch_size),
                )
        except Exception as exc:
            st.error(f"Benchmark not completed: {exc}")
        else:
            st.session_state["activelearn_benchmark"] = result
            st.success("Quick comparison completed. Results are available in the next tab.")
    result: BenchmarkResult | None = st.session_state.get("activelearn_benchmark")
    if result is not None:
        latest = result.curves.sort_values("n_observed").groupby("policy", as_index=False).tail(1)
        st.dataframe(
            latest[["policy", "n_observed", "mae", "rmse", "r2", "best_observed", "aulc"]],
            use_container_width=True,
            hide_index=True,
        )


def _benchmark_figure(result: BenchmarkResult) -> bytes:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for policy, group in result.curves.groupby("policy"):
        ordered = group.sort_values("n_observed")
        axis.plot(ordered["n_observed"], ordered["mae"], marker="o", label=policy)
    axis.set_xlabel("Measured observations")
    axis.set_ylabel("MAE on H")
    axis.set_title("ActiveLearn-ED · one-seed preview")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=180)
    plt.close(figure)
    return output.getvalue()


def _render_results() -> None:
    st.markdown("### Results & Figures")
    result: BenchmarkResult | None = st.session_state.get("activelearn_benchmark")
    if result is None:
        st.info("Run a quick benchmark to generate curves and tables.")
        return
    if st.button("Delete benchmark preview"):
        st.session_state.pop("activelearn_benchmark", None)
        st.rerun()
    st.caption("One-seed preview · do not use as a manuscript result.")
    chart = result.curves.pivot(index="n_observed", columns="policy", values="mae")
    st.line_chart(chart, x_label="Measured observations", y_label="MAE on test H")
    summary = (
        result.curves.sort_values("n_observed")
        .groupby("policy", as_index=False)
        .tail(1)[["policy", "n_observed", "mae", "rmse", "r2", "best_observed", "top_decile_recovery", "aulc"]]
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Curve CSV", result.curves.to_csv(index=False), "benchmark_curves.csv", "text/csv")
    d2.download_button(
        "Acquisitions CSV", result.acquisitions.to_csv(index=False), "benchmark_acquisitions.csv", "text/csv"
    )
    d3.download_button("Split CSV", result.split.to_csv(index=False), "benchmark_split.csv", "text/csv")
    d4.download_button("PNG figure", _benchmark_figure(result), "benchmark_mae.png", "image/png")


def _campaign_picker(
    service: CampaignService,
    key: str,
    *,
    update_shared: bool = True,
) -> str | None:
    campaigns = service.list_campaigns()
    if campaigns.empty:
        st.info("There are no persistent campaigns yet.")
        return None
    labels = {
        row.campaign_uuid: (
            f"{row.name} · {_created_label(row.created_at)} · "
            f"{str(row.mode).replace('_', ' ')} · {str(row.campaign_uuid)[:8]}"
        )
        for row in campaigns.itertuples()
    }
    saved = st.session_state.get("activelearn_selected_campaign")
    if key in st.session_state and st.session_state[key] not in labels:
        st.session_state.pop(key, None)
    default = list(labels).index(saved) if saved in labels else 0
    selected = st.selectbox(
        "Campaign",
        list(labels),
        index=default,
        format_func=labels.get,
        key=key,
    )
    if update_shared:
        st.session_state["activelearn_selected_campaign"] = selected
    return selected


def _render_campaigns(service: CampaignService) -> None:
    st.markdown("### Campaigns")
    flash = st.session_state.pop("activelearn_flash", None)
    if flash:
        st.success(flash)
    campaign_uuid = _campaign_picker(service, "activelearn_campaign_picker")
    if campaign_uuid is None:
        return
    campaign = service.get_campaign(campaign_uuid)
    schema = service.schema_for(campaign_uuid)
    frame = service.load_dataset(campaign_uuid)
    endpoint = pd.to_numeric(frame[schema.endpoint_column], errors="coerce")
    items = service.batch_items(campaign_uuid)
    measured_new = int(items.get("measurement", pd.Series(dtype=float)).notna().sum())
    metrics = st.columns(4)
    metrics[0].metric("Available measurements", int(np.isfinite(endpoint).sum()))
    metrics[1].metric("Unmeasured pool", int((~np.isfinite(endpoint)).sum()))
    metrics[2].metric("Acquired budget", measured_new)
    metrics[3].metric("Unit", schema.endpoint_unit or "not specified")
    st.caption(
        f"Created {_created_label(campaign['created_at'])} · UUID `{campaign_uuid}` · "
        f"objective `{schema.objective.value}` · source hash `{campaign['dataset_hash'][:16]}…`"
    )
    st.markdown("**Campaign folder**")
    st.code(str(Path(campaign["dataset_path"]).parent), language=None)
    open_batch = service.open_batch(campaign_uuid)
    if open_batch.empty:
        st.info(
            "Step 1 of 3 · No open proposal exists for this campaign. Choose a batch size and calculate "
            "the next candidates."
        )
        batch_size = st.number_input("Next batch size", min_value=1, value=5, step=1)
        if st.button("Calculate greedy proposal", type="primary"):
            try:
                with st.spinner("Training the ensemble and ranking candidates…"):
                    service.propose(campaign_uuid, int(batch_size))
            except Exception as exc:
                st.error(f"Proposal not generated: {exc}")
            else:
                st.rerun()
    else:
        batch_uuid = str(open_batch["batch_uuid"].iloc[0])
        status = str(open_batch["status"].iloc[0])
        st.markdown(f"#### Batch {int(open_batch['iteration'].iloc[0])} · `{status}`")
        visible = open_batch[
            ["object_id", "reservation_order", "mu", "u", "diversity", "norm_u", "norm_d", "norm_p", "score"]
        ]
        st.dataframe(visible, use_container_width=True, hide_index=True)
        st.download_button(
            "Export batch CSV",
            visible.to_csv(index=False),
            f"batch_{batch_uuid}.csv",
            "text/csv",
        )
        if status == "proposed":
            st.success(
                "Step 2 of 3 · The proposal is ready. Review the selected objects, confirm the statement "
                "below, then click Book batch."
            )
            confirmed = st.checkbox(
                "I confirm that I want to book this batch. Measurements will be associated with these IDs."
            )
            action_a, action_b = st.columns(2)
            if action_a.button(
                "Book batch",
                type="primary",
                disabled=not confirmed,
                help="Confirm the checkbox first to reserve this proposed batch.",
                use_container_width=True,
            ):
                try:
                    service.book(batch_uuid)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
            cancel_confirmed = st.checkbox("I confirm cancellation of the unbooked proposal.")
            if action_b.button(
                "Cancel proposal",
                disabled=not cancel_confirmed,
                use_container_width=True,
            ):
                try:
                    service.cancel(batch_uuid)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
        elif status == "booked":
            st.info(
                "Step 3 of 3 · This batch is booked. Enter newly measured endpoint values below, import "
                "them, and then close the batch when appropriate."
            )
            editor = visible[["object_id", "mu", "u", "diversity", "score"]].copy()
            editor["measurement"] = np.nan
            edited = st.data_editor(
                editor,
                use_container_width=True,
                hide_index=True,
                disabled=["object_id", "mu", "u", "diversity", "score"],
                column_config={
                    "measurement": st.column_config.NumberColumn(
                        f"Measurement ({schema.endpoint_unit or 'unit not specified'})"
                    )
                },
                key=f"measurements_{batch_uuid}",
            )
            add_col, close_col = st.columns(2)
            if add_col.button("Import entered measurements", type="primary"):
                values = edited.loc[edited["measurement"].notna(), ["object_id", "measurement"]]
                if values.empty:
                    st.warning("Enter at least one measurement.")
                else:
                    try:
                        service.add_measurements(batch_uuid, values)
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        st.rerun()
            close_confirmed = st.checkbox("Close the batch even if some measurements are missing.")
            if close_col.button("Close partially", disabled=not close_confirmed):
                try:
                    service.close_partial(batch_uuid)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
    history = service.batches(campaign_uuid)
    if not history.empty:
        st.markdown("#### Batch history")
        st.dataframe(history, use_container_width=True, hide_index=True)


def _render_audit_export(service: CampaignService) -> None:
    st.markdown("### Audit & Export")
    with st.expander("ActiveLearn storage locations"):
        st.markdown("**Database**")
        st.code(str(CAMPAIGN_DATABASE.resolve()), language=None)
        st.markdown("**Saved campaign folders**")
        st.code(str(CAMPAIGN_STORAGE.resolve()), language=None)
        st.markdown("**Recoverable deleted files**")
        st.code(str((CAMPAIGN_STORAGE.parent / "trash").resolve()), language=None)
        st.caption(
            "Example and source-data folders are application assets and should not be deleted when resetting campaigns."
        )
    campaign_uuid = _campaign_picker(
        service,
        "activelearn_audit_picker",
        update_shared=False,
    )
    if campaign_uuid is not None:
        campaign = service.get_campaign(campaign_uuid)
        audit = service.audit(campaign_uuid)
        st.json(
            {
                "campaign_uuid": campaign_uuid,
                "dataset_hash": campaign["dataset_hash"],
                "mode": campaign["mode"],
                "schema": campaign["schema"],
                "weights": campaign["weights"],
                "model": campaign["config"],
            },
            expanded=False,
        )
        st.dataframe(audit, use_container_width=True, hide_index=True)
        st.download_button(
            "Export campaign ZIP",
            export_campaign_zip(CAMPAIGN_DATABASE, campaign_uuid),
            f"activelearn_campaign_{campaign_uuid}.zip",
            "application/zip",
            type="primary",
        )
        st.markdown("#### Delete stored campaign")
        st.warning(
            "Deletion removes the campaign from SQLite and moves its files to `runtime/trash` for recovery. "
            "Export a ZIP first if you need a portable backup."
        )
        confirmation = st.text_input(
            f"Type the full campaign UUID to confirm deletion: {campaign_uuid}",
            key=f"delete_campaign_confirmation_{campaign_uuid}",
        )
        if st.button(
            "Delete stored campaign",
            type="secondary",
            disabled=confirmation.strip() != campaign_uuid,
            key=f"delete_campaign_{campaign_uuid}",
        ):
            try:
                recovery = service.delete_campaign(campaign_uuid)
            except Exception as exc:
                st.error(f"Campaign could not be deleted: {exc}")
            else:
                for key in (
                    "activelearn_selected_campaign",
                    "activelearn_campaign_picker",
                    "activelearn_audit_picker",
                ):
                    st.session_state.pop(key, None)
                if service.list_campaigns().empty:
                    st.session_state["activelearn_section"] = "Overview"
                if recovery is None:
                    st.success("Campaign records deleted. No stored campaign directory was present.")
                else:
                    st.success(f"Campaign deleted. Recoverable files were moved to {recovery}.")
                st.rerun()
    st.markdown("#### Reset all saved campaigns")
    st.warning(
        "This removes every campaign from the active list and moves all campaign folders to `runtime/trash`. "
        "Example CSV files and source datasets are preserved."
    )
    reset_confirmation = st.text_input(
        "Type RESET ALL CAMPAIGNS to confirm",
        key="activelearn_reset_confirmation",
    )
    if st.button(
        "Reset all saved campaigns",
        disabled=reset_confirmation.strip() != "RESET ALL CAMPAIGNS",
        key="activelearn_reset_all",
    ):
        campaign_ids = service.list_campaigns()["campaign_uuid"].astype(str).tolist()
        for stored_uuid in campaign_ids:
            service.delete_campaign(stored_uuid)
        for key in (
            "activelearn_selected_campaign",
            "activelearn_campaign_picker",
            "activelearn_audit_picker",
            "activelearn_frame",
            "activelearn_schema",
            "activelearn_source_name",
            "activelearn_benchmark",
            "activelearn_reset_confirmation",
        ):
            st.session_state.pop(key, None)
        st.session_state["activelearn_upload_revision"] = (
            st.session_state.get("activelearn_upload_revision", 0) + 1
        )
        st.session_state["activelearn_section"] = "Overview"
        st.session_state["activelearn_global_notice"] = (
            f"Reset complete: {len(campaign_ids)} campaigns moved to runtime/trash."
        )
        st.rerun()


def _activelearn_navigation(service: CampaignService) -> str:
    frame, schema = _current_input()
    benchmark_ready = False
    if frame is not None and schema is not None and schema.endpoint_column in frame:
        endpoint = pd.to_numeric(frame[schema.endpoint_column], errors="coerce")
        benchmark_ready = bool(len(endpoint)) and bool(np.isfinite(endpoint).all())
    has_results = st.session_state.get("activelearn_benchmark") is not None
    has_campaigns = not service.list_campaigns().empty

    sections = (
        ("Overview", "overview", True, "Workflow summary"),
        ("Data & Quality", "data", True, "Upload, map, restore, or load an example"),
        (
            "Benchmark",
            "benchmark",
            benchmark_ready,
            "Requires a loaded dataset with a finite endpoint in every row",
        ),
        (
            "Results & Figures",
            "results",
            has_results,
            "Requires a completed benchmark",
        ),
        (
            "Campaigns",
            "campaigns",
            has_campaigns,
            "Requires at least one saved campaign",
        ),
        (
            "Audit & Export",
            "audit",
            has_campaigns,
            "Requires at least one saved campaign",
        ),
        ("Quick Start Guide", "guide", True, "Read the complete guide"),
    )
    availability = {label: enabled for label, _, enabled, _ in sections}
    current = st.session_state.get("activelearn_section", "Overview")
    if current not in availability or not availability[current]:
        current = "Data & Quality" if current != "Overview" else "Overview"
        st.session_state["activelearn_section"] = current

    st.caption("Available sections are enabled. Grey sections unlock when their prerequisites are satisfied.")
    navigation_columns = st.columns(len(sections), gap="small")
    for column, (label, slug, enabled, help_text) in zip(navigation_columns, sections):
        if column.button(
            label,
            key=f"activelearn_nav_{slug}",
            type="primary" if current == label else "secondary",
            disabled=not enabled,
            help=help_text,
            use_container_width=True,
        ):
            st.session_state["activelearn_section"] = label
            st.rerun()
    return current


def render_activelearn() -> None:
    tool_intro(PROJECTS[0], "Active learning for experimental design")
    service = _service()
    section = _activelearn_navigation(service)
    notice = st.session_state.pop("activelearn_global_notice", None)
    if notice:
        st.success(notice)
    st.divider()
    if section == "Overview":
        _render_overview()
    elif section == "Data & Quality":
        _render_data_quality(service)
    elif section == "Benchmark":
        _render_benchmark()
    elif section == "Results & Figures":
        _render_results()
    elif section == "Campaigns":
        _render_campaigns(service)
    elif section == "Audit & Export":
        _render_audit_export(service)
    else:
        _render_manual()
